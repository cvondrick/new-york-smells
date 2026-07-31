"""Cross-modal retrieval (paper Table 1).

A smell embedding queries a gallery of image embeddings; we report where the
true pair lands.

The published gallery
---------------------
The paper reports ``N = 933`` while the object-level test split holds 1036
samples. The difference is a 10% validation carve-out taken with a fixed
generator::

    val_size  = int(0.1 * 1036) = 103
    test_size = 1036 - 103      = 933
    random_split(test, [933, 103], generator=manual_seed(42))

`carve_gallery` reproduces that split, and the 103 held-out samples are what
``sweep`` selects checkpoints on, so the reported gallery is used for reporting
only.

Queries rank against the whole gallery by default, as in the paper. Pass
``--set eval.gallery_size=N`` to rank against a random subsample instead.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, random_split

from ..config import Config, add_config_args, config_from_args
from ..data.dataset import SmellDataset
from ..models import COIP, load_checkpoint
from ..utils import seed_everything, setup_logging


@dataclass
class RetrievalMetrics:
    n_queries: int
    gallery_size: int
    mean_rank: float
    median_rank: float
    recall: dict[int, float]
    #: Filled in by `evaluate`/`sweep`, so a results file describes its own run.
    smell_encoder: str | None = None
    split: str | None = None
    checkpoint: str | None = None

    def as_row(self) -> dict[str, float]:
        row = {
            "mean_rank": round(self.mean_rank, 1),
            "median_rank": float(self.median_rank),
        }
        for k, v in sorted(self.recall.items()):
            row[f"recall@{k}"] = round(v, 2)
        return row


def carve_gallery(dataset: SmellDataset, val_fraction: float, seed: int):
    """Split the test set into (gallery, val) reproducing the published N."""
    n_total = len(dataset)
    n_val = int(val_fraction * n_total)
    n_gallery = n_total - n_val
    generator = torch.Generator().manual_seed(seed)
    gallery, val = random_split(dataset, [n_gallery, n_val], generator=generator)
    return gallery, val


@torch.no_grad()
def encode(model: COIP, loader: DataLoader, smell_input: str, device: torch.device):
    model.eval()
    images, smells = [], []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        smell = batch[smell_input].to(device, non_blocking=True)
        image_emb, smell_emb = model(image, smell)
        images.append(image_emb.float().cpu())
        smells.append(smell_emb.float().cpu())
    return torch.cat(images), torch.cat(smells)


def retrieval_metrics(
    image_emb: torch.Tensor,
    smell_emb: torch.Tensor,
    recall_at: tuple[int, ...] = (5, 10, 20),
    gallery_size: int | None = None,
    seed: int = 0,
) -> RetrievalMetrics:
    """Rank the true image for each smell query.

    Embeddings are L2-normalised, so a dot product is the cosine similarity.
    """
    n = image_emb.size(0)
    if smell_emb.size(0) != n:
        raise ValueError("image and smell embeddings must have the same length")

    if gallery_size is None or gallery_size >= n:
        # Full gallery: rank of the diagonal entry in the similarity matrix.
        sim = smell_emb @ image_emb.t()  # (queries, gallery)
        positive = sim.diagonal().unsqueeze(1)
        # 1-based rank = how many gallery items score strictly higher, plus one.
        ranks = (sim > positive).sum(dim=1) + 1
        effective_gallery = n
    else:
        generator = torch.Generator().manual_seed(seed)
        ranks_list = []
        for q in range(n):
            others = torch.cat([torch.arange(q), torch.arange(q + 1, n)])
            picked = others[torch.randperm(n - 1, generator=generator)[: gallery_size - 1]]
            gallery = torch.cat([image_emb[picked], image_emb[q : q + 1]])
            sim = smell_emb[q] @ gallery.t()
            ranks_list.append(int((sim > sim[-1]).sum().item()) + 1)
        ranks = torch.tensor(ranks_list)
        effective_gallery = gallery_size

    ranks_f = ranks.float()
    sorted_ranks = ranks.sort().values
    # Upper median: `sorted(ranks)[len//2]`, which reports an achieved rank
    # rather than averaging the middle two into a value no query attained.
    median = float(sorted_ranks[len(sorted_ranks) // 2].item())
    recall = {k: float((ranks <= k).float().mean().item() * 100.0) for k in recall_at}
    return RetrievalMetrics(
        n_queries=n,
        gallery_size=effective_gallery,
        mean_rank=float(ranks_f.mean().item()),
        median_rank=median,
        recall=recall,
    )


def chance_metrics(gallery_size: int, recall_at: tuple[int, ...] = (5, 10, 20)) -> RetrievalMetrics:
    """Expected metrics for a random ranking, as a sanity check.

    Mean rank is (N+1)/2 -- the paper's 467 for N=933.
    """
    return RetrievalMetrics(
        n_queries=gallery_size,
        gallery_size=gallery_size,
        mean_rank=(gallery_size + 1) / 2,
        median_rank=float((gallery_size + 1) // 2),
        recall={k: 100.0 * k / gallery_size for k in recall_at},
    )


def evaluate(cfg: Config, checkpoint: str | None = None) -> RetrievalMetrics:
    logger = setup_logging()
    seed_everything(cfg.train.seed, cfg.train.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = SmellDataset(
        root=cfg.data.root,
        split=cfg.data.split,
        mode="test",
        raw_length=cfg.data.raw_length,
        image_size=cfg.data.image_size,
        resize_size=cfg.data.resize_size,
        seed=cfg.train.seed,
        source=cfg.data.source,
    )
    logger.info(dataset.describe())

    gallery, _val = carve_gallery(dataset, cfg.eval.val_fraction, cfg.eval.split_seed)
    logger.info("gallery N=%d (val held out: %d)", len(gallery), len(dataset) - len(gallery))

    loader = DataLoader(
        gallery,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
    )

    model = COIP.from_config(cfg.model, seq_len=dataset.seq_len).to(device)
    ckpt_path = checkpoint or cfg.checkpoint
    if ckpt_path:
        report = load_checkpoint(model, ckpt_path)
        logger.info(
            "loaded %d tensors from %s%s (epoch %s)",
            report["n_loaded"],
            ckpt_path,
            " [keys remapped]" if report["legacy"] else "",
            report["epoch"],
        )
        if report["missing"]:
            logger.warning("%d params NOT in checkpoint, left at init: %s",
                           len(report["missing"]), report["missing"][:5])
    else:
        logger.warning("no checkpoint: evaluating randomly initialised weights")

    image_emb, smell_emb = encode(model, loader, cfg.model.smell_input, device)
    metrics = retrieval_metrics(
        image_emb, smell_emb, cfg.eval.recall_at, cfg.eval.gallery_size, cfg.train.seed
    )
    metrics.smell_encoder = cfg.model.smell_encoder
    metrics.split = cfg.data.split
    logger.info("N=%d  mean_rank=%.1f  median_rank=%.0f  %s",
                metrics.gallery_size, metrics.mean_rank, metrics.median_rank,
                "  ".join(f"R@{k}={v:.2f}" for k, v in sorted(metrics.recall.items())))
    return metrics


def sweep(cfg: Config, checkpoints: list[Path], stride: int = 1) -> RetrievalMetrics:
    """Pick a checkpoint on the validation carve-out, then report on the gallery.

    Training runs save periodically, so this scores each saved checkpoint on the
    103 held-out validation samples, keeps the best, and reports that one on the
    gallery. Selection and reporting therefore use disjoint samples.
    """
    logger = setup_logging()
    seed_everything(cfg.train.seed, cfg.train.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = SmellDataset(
        root=cfg.data.root, split=cfg.data.split, mode="test",
        raw_length=cfg.data.raw_length, image_size=cfg.data.image_size,
        resize_size=cfg.data.resize_size, seed=cfg.train.seed,
        source=cfg.data.source,
    )
    gallery, val = carve_gallery(dataset, cfg.eval.val_fraction, cfg.eval.split_seed)
    loader_kwargs = dict(batch_size=cfg.train.batch_size, shuffle=False,
                         num_workers=cfg.data.num_workers, pin_memory=True)
    val_loader = DataLoader(val, **loader_kwargs)
    gallery_loader = DataLoader(gallery, **loader_kwargs)

    model = COIP.from_config(cfg.model, seq_len=dataset.seq_len).to(device)
    candidates = checkpoints[::stride]
    logger.info("sweeping %d of %d checkpoints on val (N=%d)",
                len(candidates), len(checkpoints), len(val))

    best_path, best_rank = None, float("inf")
    for path in candidates:
        load_checkpoint(model, path)
        image_emb, smell_emb = encode(model, val_loader, cfg.model.smell_input, device)
        rank = retrieval_metrics(image_emb, smell_emb, cfg.eval.recall_at).mean_rank
        if rank < best_rank:
            best_rank, best_path = rank, path
            logger.info("  %s: val mean_rank %.1f  <- best", path.name, rank)

    logger.info("selected %s (val mean_rank %.1f)", best_path, best_rank)
    load_checkpoint(model, best_path)
    image_emb, smell_emb = encode(model, gallery_loader, cfg.model.smell_input, device)
    metrics = retrieval_metrics(
        image_emb, smell_emb, cfg.eval.recall_at, cfg.eval.gallery_size, cfg.train.seed
    )
    metrics.smell_encoder = cfg.model.smell_encoder
    metrics.split = cfg.data.split
    metrics.checkpoint = str(best_path)
    logger.info("N=%d  mean_rank=%.1f  median_rank=%.0f  %s",
                metrics.gallery_size, metrics.mean_rank, metrics.median_rank,
                "  ".join(f"R@{k}={v:.2f}" for k, v in sorted(metrics.recall.items())))
    return metrics


def _epoch_sorted(paths: list[Path]) -> list[Path]:
    def epoch(p: Path) -> int:
        digits = "".join(c for c in p.stem if c.isdigit())
        return int(digits) if digits else 0
    return sorted(paths, key=epoch)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="cross-modal retrieval evaluation (Table 1)")
    add_config_args(parser)
    parser.add_argument("--checkpoint", default=None, help="path to a checkpoint to evaluate")
    parser.add_argument(
        "--pretrained", default=None, metavar="ENCODER",
        help="evaluate a released checkpoint, downloading it if needed "
             "(transformer | cnn | mlp | smellprint)",
    )
    parser.add_argument(
        "--sweep", default=None, metavar="DIR",
        help="select the best epoch in DIR on the validation carve-out, then report on the gallery",
    )
    parser.add_argument("--sweep-stride", type=int, default=1, help="evaluate every Nth checkpoint")
    parser.add_argument("--out", default=None, help="write metrics as JSON here")
    args = parser.parse_args(argv)

    cfg = config_from_args(args)
    checkpoint = args.checkpoint
    if args.pretrained:
        from ..models.pretrained import checkpoint_path
        checkpoint = str(checkpoint_path(args.pretrained))
        cfg.model.smell_encoder = args.pretrained
        cfg.model.__post_init__()
    if args.sweep:
        paths = _epoch_sorted(list(Path(args.sweep).glob("*.pth")))
        if not paths:
            parser.error(f"no .pth files in {args.sweep}")
        metrics = sweep(cfg, paths, args.sweep_stride)
    else:
        metrics = evaluate(cfg, checkpoint)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(asdict(metrics), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
