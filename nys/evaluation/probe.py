"""Linear probing of the olfaction representation (paper Table 2).

A single ``Linear(embed_dim, n_classes)`` on top of the smell tower, trained
with cross-entropy and reported as top-1 accuracy. Three arms:

``rand``
    Frozen, randomly initialised encoder. The reference floor: how much is
    decodable from an untrained projection of the sensor signal.
``ssl``
    Frozen COIP encoder. This is the quality of the learned representation, and
    the number the paper reports.
``scratch``
    Encoder and head trained together, supervised, from scratch. The
    fully-supervised comparison.

For the two frozen arms the smell branch sees no augmentation, so features are
identical across epochs. They are encoded once and the probe trains on the
cached matrix -- numerically the same as re-encoding every epoch, and orders of
magnitude faster.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ..config import Config, add_config_args, config_from_args
from ..data.dataset import SmellDataset
from ..models import COIP, LinearProbe, load_checkpoint
from ..utils import (
    AverageMeter,
    adjust_learning_rate,
    macro_accuracy,
    seed_everything,
    setup_logging,
    topk_accuracy,
)


@dataclass
class ProbeMetrics:
    task: str
    arm: str
    smell_encoder: str
    split: str
    n_classes: int
    n_train: int
    n_test: int
    top1: float
    top1_best: float
    best_epoch: int
    chance: float
    #: Mean per-class recall, which weights every class equally regardless of
    #: its frequency. That matters on `material`, where one class is 13.7% of
    #: the test set.
    macro_top1: float = 0.0

    def as_row(self) -> dict[str, float]:
        return {
            "top1": round(self.top1, 2),
            "macro_top1": round(self.macro_top1, 2),
            "top1_best": round(self.top1_best, 2),
            "chance": round(self.chance, 2),
        }


def build_datasets(cfg: Config) -> tuple[SmellDataset, SmellDataset]:
    common = dict(
        root=cfg.data.root,
        split=cfg.data.split,
        raw_length=cfg.data.raw_length,
        task=cfg.probe.task,
        image_size=cfg.data.image_size,
        resize_size=cfg.data.resize_size,
        seed=cfg.train.seed,
        source=cfg.data.source,
        load_image=False,  # probing touches the smell tower only
    )
    train_set = SmellDataset(
        mode="train", balance_categories=cfg.data.balance_categories, **common
    )
    test_set = SmellDataset(mode="test", norm_stats=train_set.stats, **common)
    return train_set, test_set


def build_encoder(cfg: Config, seq_len: int, device: torch.device, logger) -> COIP:
    """The smell tower for this arm, with the image tower left unused."""
    pretrained_image = cfg.model.pretrained and cfg.probe.arm != "rand"
    model = COIP(
        smell_encoder=cfg.model.smell_encoder,
        embed_dim=cfg.model.embed_dim,
        pretrained=pretrained_image,
        seq_len=seq_len,
        n_sensors=cfg.model.n_sensors,
    ).to(device)

    if cfg.probe.arm == "ssl":
        if not cfg.checkpoint:
            raise ValueError("probe.arm='ssl' needs a pretrained checkpoint (--set checkpoint=...)")
        report = load_checkpoint(model, cfg.checkpoint)
        logger.info("loaded %d tensors from %s", report["n_loaded"], cfg.checkpoint)
        if report["missing"]:
            logger.warning("%d params not in checkpoint: %s",
                           len(report["missing"]), report["missing"][:5])
    elif cfg.checkpoint:
        logger.warning("arm=%r ignores checkpoint=%s", cfg.probe.arm, cfg.checkpoint)
    return model


@torch.no_grad()
def encode_features(model: COIP, loader: DataLoader, cfg: Config, device: torch.device):
    """Cache (features, labels) for a frozen encoder."""
    model.eval()
    feats, labels = [], []
    for batch in loader:
        smell = batch[cfg.model.smell_input].to(device, non_blocking=True)
        feats.append(
            model.encode_smell(smell, return_penultimate=cfg.probe.penultimate).float().cpu()
        )
        labels.append(batch["label"])
    return torch.cat(feats), torch.cat(labels)


def _run_probe_epoch(probe, loader, criterion, optimizer, device, train: bool, n_classes: int):
    probe.train(train)
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    preds, targets = [], []
    with torch.set_grad_enabled(train):
        for features, target in loader:
            features = features.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            logits = probe(features)
            loss = criterion(logits, target)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            loss_meter.update(loss.item(), target.size(0))
            acc_meter.update(topk_accuracy(logits, target)[0], target.size(0))
            preds.append(logits.argmax(1).cpu())
            targets.append(target.cpu())
    macro = macro_accuracy(torch.cat(preds), torch.cat(targets), n_classes)
    return loss_meter.avg, acc_meter.avg, macro


def _end_to_end_epoch(model, probe, loader, criterion, optimizer, cfg, device, train, n_classes):
    model.train(train)
    probe.train(train)
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    preds, targets = [], []
    with torch.set_grad_enabled(train):
        for batch in loader:
            smell = batch[cfg.model.smell_input].to(device, non_blocking=True)
            target = batch["label"].to(device, non_blocking=True)
            logits = probe(model.encode_smell(smell, return_penultimate=cfg.probe.penultimate))
            loss = criterion(logits, target)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            loss_meter.update(loss.item(), target.size(0))
            acc_meter.update(topk_accuracy(logits, target)[0], target.size(0))
            preds.append(logits.argmax(1).cpu())
            targets.append(target.cpu())
    macro = macro_accuracy(torch.cat(preds), torch.cat(targets), n_classes)
    return loss_meter.avg, acc_meter.avg, macro


def _make(name: str, params, lr: float, cfg: Config) -> torch.optim.Optimizer:
    if name == "sgd":
        return torch.optim.SGD(
            params, lr=lr, momentum=cfg.probe.momentum, weight_decay=cfg.probe.weight_decay
        )
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=cfg.probe.weight_decay)
    raise ValueError(f"unknown probe optimizer {name!r}; choose 'sgd' or 'adam'")


def _build_optimizer(params, cfg: Config) -> torch.optim.Optimizer:
    """Optimizer for a frozen-encoder probe: a single linear layer."""
    return _make(cfg.probe.optimizer, params, cfg.probe.lr, cfg)


def _build_scratch_optimizer(encoder_params, head_params, cfg: Config) -> torch.optim.Optimizer:
    """Two param groups: the encoder trains gently, the head keeps the probe rate.

    `probe.lr` is 1.0 because a single linear layer on a frozen representation
    tolerates it; encoder weights do not, and diverge under SGD at that rate.
    The two therefore get separate rates and, where they differ, separate
    optimizers.
    """
    if cfg.probe.scratch_optimizer != cfg.probe.optimizer:
        # Different families can't share param groups; the encoder's choice wins
        # since it owns almost all of the parameters.
        return _make(
            cfg.probe.scratch_optimizer,
            list(encoder_params) + list(head_params),
            cfg.probe.scratch_lr,
            cfg,
        )
    opt = _make(cfg.probe.scratch_optimizer, encoder_params, cfg.probe.scratch_lr, cfg)
    opt.add_param_group({"params": list(head_params), "lr": cfg.probe.lr})
    return opt


def run_probe(cfg: Config) -> ProbeMetrics:
    logger = setup_logging()
    seed_everything(cfg.train.seed, cfg.train.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set, test_set = build_datasets(cfg)
    logger.info("%s | arm=%s", train_set.describe(), cfg.probe.arm)
    logger.info(test_set.describe())
    assert train_set.labels is not None and test_set.labels is not None
    n_classes = train_set.labels.n_classes

    model = build_encoder(cfg, train_set.seq_len, device, logger)
    feature_dim = cfg.model.embed_dim
    if cfg.probe.penultimate:
        with torch.no_grad():
            probe_batch = torch.zeros(
                (2, cfg.model.n_sensors) if cfg.model.smell_input == "smellprint"
                else (2, train_set.seq_len, cfg.model.n_sensors),
                device=device,
            )
            feature_dim = model.encode_smell(probe_batch, return_penultimate=True).shape[1]

    probe = LinearProbe(feature_dim, n_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    frozen = cfg.probe.arm in {"rand", "ssl"}

    if frozen:
        for p in model.parameters():
            p.requires_grad = False
        # num_workers=0 throughout: with images off a sample is a few KB of
        # cached float array, so worker IPC costs more than it saves, and an
        # in-process loader keeps the dataset's array cache warm across epochs.
        raw_train = DataLoader(train_set, batch_size=cfg.probe.batch_size, shuffle=False)
        raw_test = DataLoader(test_set, batch_size=cfg.probe.batch_size, shuffle=False)
        xtr, ytr = encode_features(model, raw_train, cfg, device)
        xte, yte = encode_features(model, raw_test, cfg, device)
        logger.info("cached features: train %s  test %s", tuple(xtr.shape), tuple(xte.shape))
        train_loader = DataLoader(TensorDataset(xtr, ytr), batch_size=cfg.probe.batch_size,
                                  shuffle=True, drop_last=False)
        test_loader = DataLoader(TensorDataset(xte, yte), batch_size=cfg.probe.batch_size,
                                 shuffle=False)
        optimizer = _build_optimizer(probe.parameters(), cfg)
    else:
        train_loader = DataLoader(train_set, batch_size=cfg.probe.batch_size, shuffle=True)
        test_loader = DataLoader(test_set, batch_size=cfg.probe.batch_size, shuffle=False)
        optimizer = _build_scratch_optimizer(
            model.smell_encoder.parameters(), probe.parameters(), cfg
        )
        logger.info("scratch: encoder %s lr=%g, head %s lr=%g",
                    cfg.probe.scratch_optimizer, cfg.probe.scratch_lr,
                    cfg.probe.optimizer, cfg.probe.lr)

    history, best, best_epoch = [], 0.0, -1
    top1 = macro = 0.0
    for epoch in range(1, cfg.probe.epochs + 1):
        lr = adjust_learning_rate(
            optimizer, epoch, cfg.probe.lr, cfg.probe.lr_decay_epochs, cfg.probe.lr_decay_rate
        )
        if frozen:
            tr_loss, tr_acc, _ = _run_probe_epoch(
                probe, train_loader, criterion, optimizer, device, True, n_classes)
            te_loss, top1, macro = _run_probe_epoch(
                probe, test_loader, criterion, optimizer, device, False, n_classes)
        else:
            tr_loss, tr_acc, _ = _end_to_end_epoch(
                model, probe, train_loader, criterion, optimizer, cfg, device, True, n_classes)
            te_loss, top1, macro = _end_to_end_epoch(
                model, probe, test_loader, criterion, optimizer, cfg, device, False, n_classes)
        history.append({"epoch": epoch, "lr": lr, "train_loss": tr_loss, "train_top1": tr_acc,
                        "test_loss": te_loss, "test_top1": top1, "test_macro_top1": macro})
        if top1 > best:
            best, best_epoch = top1, epoch
        if epoch % 10 == 0 or epoch == cfg.probe.epochs:
            logger.info("epoch %3d  train %.2f%%  test %.2f%% (macro %.2f%%)  (best %.2f%% @ %d)",
                        epoch, tr_acc, top1, macro, best, best_epoch)

    metrics = ProbeMetrics(
        task=cfg.probe.task,
        arm=cfg.probe.arm,
        smell_encoder=cfg.model.smell_encoder,
        split=cfg.data.split,
        n_classes=n_classes,
        n_train=len(train_set),
        n_test=len(test_set),
        top1=top1,               # final epoch -- the headline number
        macro_top1=macro,
        top1_best=best,          # best epoch reached, reported alongside it
        best_epoch=best_epoch,
        chance=train_set.labels.chance(),
    )
    logger.info(
        "%s/%s: top1 %.2f%% (last) / %.2f%% (best@%d), macro %.2f%%, chance %.2f%%",
        metrics.task, metrics.arm, metrics.top1, metrics.top1_best,
        metrics.best_epoch, metrics.macro_top1, metrics.chance,
    )

    out = Path(cfg.output_dir) / f"probe_{cfg.probe.task}_{cfg.probe.arm}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"metrics": asdict(metrics), "history": history}, indent=2))
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="linear probing of the smell encoder (Table 2)")
    add_config_args(parser)
    parser.add_argument("--task", default=None, choices=["scene", "object", "material"])
    parser.add_argument("--arm", default=None, choices=["rand", "ssl", "scratch"])
    parser.add_argument("--checkpoint", default=None, help="path to a checkpoint")
    parser.add_argument(
        "--pretrained", default=None, metavar="ENCODER",
        help="probe a released checkpoint, downloading it if needed "
             "(transformer | cnn | mlp | smellprint)",
    )
    args = parser.parse_args(argv)

    cfg = config_from_args(args)
    if args.task:
        cfg.probe.task = args.task
    if args.arm:
        cfg.probe.arm = args.arm
    if args.pretrained:
        from ..models.pretrained import checkpoint_path
        cfg.model.smell_encoder = args.pretrained
        cfg.model.__post_init__()
        cfg.checkpoint = str(checkpoint_path(args.pretrained))
        cfg.probe.arm = args.arm or "ssl"
    elif args.checkpoint:
        cfg.checkpoint = args.checkpoint
    cfg.probe.__post_init__()
    run_probe(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
