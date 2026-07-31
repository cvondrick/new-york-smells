"""Contrastive pretraining (COIP).

    python -m nys.train --config configs/coip_transformer.yaml --set output_dir=runs/transformer

One loop, one loss, one model: the smell encoder is a config field, so all four
encoders train through this same path.

Model selection runs on the validation carve-out described in
``evaluation.retrieval``, which the reported gallery never sees.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import Config, add_config_args, config_from_args
from .data.dataset import SmellDataset
from .evaluation.retrieval import carve_gallery, encode, retrieval_metrics
from .losses import build_loss
from .models import COIP, load_checkpoint, save_checkpoint
from .utils import (
    AverageMeter,
    adjust_learning_rate,
    count_parameters,
    seed_everything,
    setup_logging,
    worker_init_fn,
)


def build_optimizer(model: COIP, cfg: Config) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.train.optimizer == "adam":
        return torch.optim.Adam(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    if cfg.train.optimizer == "sgd":
        return torch.optim.SGD(
            params,
            lr=cfg.train.lr,
            momentum=cfg.train.momentum,
            weight_decay=cfg.train.weight_decay,
        )
    raise ValueError(f"unknown optimizer {cfg.train.optimizer!r}; choose 'adam' or 'sgd'")


def train_one_epoch(model, loader, criterion, optimizer, epoch, cfg, device, logger) -> dict:
    model.train()
    loss_meter, i2s_meter, s2i_meter = AverageMeter(), AverageMeter(), AverageMeter()
    data_time, batch_time = AverageMeter(), AverageMeter()
    smell_key = cfg.model.smell_input
    needs_index = cfg.train.loss == "memory_bank_cmc"

    end = time.time()
    for step, batch in enumerate(loader):
        data_time.update(time.time() - end)
        image = batch["image"].to(device, non_blocking=True)
        smell = batch[smell_key].to(device, non_blocking=True)

        image_emb, smell_emb = model(image, smell)
        if needs_index:
            out = criterion(image_emb, smell_emb, batch["index"].to(device, non_blocking=True))
        else:
            out = criterion(image_emb, smell_emb)

        optimizer.zero_grad(set_to_none=True)
        out["loss"].backward()
        optimizer.step()

        n = image.size(0)
        loss_meter.update(out["loss"].item(), n)
        i2s_meter.update(out["loss_image_to_smell"].item(), n)
        s2i_meter.update(out["loss_smell_to_image"].item(), n)
        batch_time.update(time.time() - end)
        end = time.time()

        if cfg.train.print_freq and step % cfg.train.print_freq == 0:
            logger.info(
                "epoch %3d [%4d/%4d]  loss %.4f (avg %.4f)  i2s %.4f  s2i %.4f  %.2fs/it (data %.2f)",
                epoch, step, len(loader), loss_meter.val, loss_meter.avg,
                i2s_meter.avg, s2i_meter.avg, batch_time.avg, data_time.avg,
            )

    return {"loss": loss_meter.avg, "i2s": i2s_meter.avg, "s2i": s2i_meter.avg}


@torch.no_grad()
def validate(model, loader, cfg, device) -> dict:
    """Retrieval on the held-out validation carve-out, for model selection."""
    image_emb, smell_emb = encode(model, loader, cfg.model.smell_input, device)
    metrics = retrieval_metrics(image_emb, smell_emb, cfg.eval.recall_at)
    return metrics.as_row() | {"n": metrics.n_queries}


def train(cfg: Config) -> Path:
    logger = setup_logging()
    seed_everything(cfg.train.seed, cfg.train.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(output_dir / "config.json")

    common = dict(
        root=cfg.data.root,
        split=cfg.data.split,
        raw_length=cfg.data.raw_length,
        image_size=cfg.data.image_size,
        resize_size=cfg.data.resize_size,
        seed=cfg.train.seed,
        source=cfg.data.source,
    )
    train_set = SmellDataset(mode="train", **common)
    test_set = SmellDataset(mode="test", norm_stats=train_set.stats, **common)
    _gallery, val_set = carve_gallery(test_set, cfg.eval.val_fraction, cfg.eval.split_seed)
    logger.info(train_set.describe())
    logger.info("%s | val carve-out: %d", test_set.describe(), len(val_set))

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        drop_last=True,  # in-batch InfoNCE needs a fixed batch size
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        persistent_workers=cfg.data.num_workers > 0,
        worker_init_fn=worker_init_fn,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
    )

    model = COIP.from_config(cfg.model, seq_len=train_set.seq_len).to(device)
    if cfg.checkpoint:
        report = load_checkpoint(model, cfg.checkpoint)
        logger.info("resumed %d tensors from %s", report["n_loaded"], cfg.checkpoint)
    logger.info(
        "model: %s smell encoder, %.1fM trainable params",
        cfg.model.smell_encoder, count_parameters(model) / 1e6,
    )

    criterion = build_loss(
        cfg.train.loss,
        n_data=len(train_set),
        embed_dim=cfg.model.embed_dim,
        temperature=cfg.train.temperature,
        k=cfg.train.nce_k,
        momentum=cfg.train.nce_m,
    ).to(device)
    optimizer = build_optimizer(model, cfg)

    history: list[dict] = []
    best = {"mean_rank": float("inf"), "epoch": -1}
    for epoch in range(1, cfg.train.epochs + 1):
        lr = adjust_learning_rate(
            optimizer, epoch, cfg.train.lr, cfg.train.lr_decay_epochs, cfg.train.lr_decay_rate
        )
        stats = train_one_epoch(
            model, train_loader, criterion, optimizer, epoch, cfg, device, logger
        )
        val = validate(model, val_loader, cfg, device)
        record = {"epoch": epoch, "lr": lr, **stats, **{f"val_{k}": v for k, v in val.items()}}
        history.append(record)
        logger.info(
            "epoch %3d done  loss %.4f  val mean_rank %.1f (N=%d)  R@10 %.2f",
            epoch, stats["loss"], val["mean_rank"], val["n"], val["recall@10"],
        )

        if val["mean_rank"] < best["mean_rank"]:
            best = {"mean_rank": val["mean_rank"], "epoch": epoch}
            save_checkpoint(model, output_dir / "best.pth", epoch, extra={"val": val})
        if cfg.train.save_freq and epoch % cfg.train.save_freq == 0:
            save_checkpoint(model, output_dir / f"ckpt_epoch_{epoch}.pth", epoch, optimizer)
        (output_dir / "history.json").write_text(json.dumps(history, indent=2))

    save_checkpoint(model, output_dir / "last.pth", cfg.train.epochs, optimizer)
    logger.info(
        "done. best val mean_rank %.1f at epoch %d -> %s",
        best["mean_rank"], best["epoch"], output_dir / "best.pth",
    )
    return output_dir / "best.pth"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="contrastive olfaction-image pretraining")
    add_config_args(parser)
    args = parser.parse_args(argv)
    train(config_from_args(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
