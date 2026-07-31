"""Probe every contrastive checkpoint in a directory for one task.

    python scripts/sweep_probe.py --ckpt-dir runs/transformer --task material

Answers "how does linear decodability of the olfaction representation develop
over contrastive pretraining?" by running the frozen-encoder probe of
`nys.evaluation.probe` against each saved epoch in turn.

The dataset is built once and reused, so the per-checkpoint cost is encoding the
smell tower plus training a linear head on the cached features. Images are never
loaded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from nys.data.dataset import SmellDataset
from nys.models import COIP, LinearProbe, load_checkpoint
from nys.utils import adjust_learning_rate, seed_everything, setup_logging, topk_accuracy

#: Matching the frozen-arm defaults in `nys.config.ProbeConfig`.
PROBE_LR = 1.0
PROBE_LR_DECAY_EPOCHS = (30, 40, 50)
PROBE_LR_DECAY_RATE = 0.2
BATCH_SIZE = 256
EMBED_DIM = 128


@torch.no_grad()
def encode(model: COIP, loader: DataLoader, smell_key: str, device: torch.device):
    """Cache (features, labels) for the frozen smell tower."""
    model.eval()
    features, labels = [], []
    for batch in loader:
        features.append(model.encode_smell(batch[smell_key].to(device)).float().cpu())
        labels.append(batch["label"])
    return torch.cat(features), torch.cat(labels)


def probe_once(train_xy, test_xy, n_classes: int, epochs: int, device: torch.device):
    """Train a linear head on cached features; return (final, best) top-1."""
    train_features, train_labels = train_xy
    test_features, test_labels = (t.to(device) for t in test_xy)

    torch.manual_seed(0)
    head = LinearProbe(EMBED_DIM, n_classes).to(device)
    optimizer = torch.optim.SGD(head.parameters(), lr=PROBE_LR, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(train_features, train_labels), batch_size=BATCH_SIZE, shuffle=True
    )

    best = final = 0.0
    for epoch in range(1, epochs + 1):
        adjust_learning_rate(
            optimizer, epoch, PROBE_LR, PROBE_LR_DECAY_EPOCHS, PROBE_LR_DECAY_RATE
        )
        head.train()
        for features, target in loader:
            loss = criterion(head(features.to(device)), target.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            final = topk_accuracy(head(test_features), test_labels)[0]
        best = max(best, final)
    return final, best


def epoch_of(path: Path) -> int:
    digits = "".join(c for c in path.stem if c.isdigit())
    return int(digits) if digits else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="probe every checkpoint in a run directory")
    parser.add_argument("--ckpt-dir", required=True, help="directory of .pth checkpoints")
    parser.add_argument("--root", default="data/new-york-smells", help="dataset root")
    parser.add_argument("--encoder", default="transformer")
    parser.add_argument("--task", default="material", choices=["scene", "object", "material"])
    parser.add_argument("--split", default="objectlevel")
    parser.add_argument("--no-balance", dest="balance", action="store_false",
                        help="do not oversample minority classes in train")
    parser.add_argument("--epochs", type=int, default=60, help="probe epochs per checkpoint")
    parser.add_argument("--out", default=None, help="write per-checkpoint results as JSON here")
    args = parser.parse_args(argv)

    logger = setup_logging()
    seed_everything(0, True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    common = dict(root=args.root, split=args.split, raw_length=14, task=args.task,
                  seed=0, load_image=False)
    train_set = SmellDataset(mode="train", balance_categories=args.balance, **common)
    test_set = SmellDataset(mode="test", norm_stats=train_set.stats, **common)
    assert train_set.labels is not None
    n_classes = train_set.labels.n_classes
    logger.info("%s | %s | balance=%s", train_set.describe(), test_set.describe(), args.balance)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    smell_key = "smellprint" if args.encoder == "smellprint" else "raw"

    model = COIP(smell_encoder=args.encoder, embed_dim=EMBED_DIM, pretrained=False,
                 seq_len=train_set.seq_len).to(device)

    paths = sorted(Path(args.ckpt_dir).glob("*.pth"), key=epoch_of)
    if not paths:
        parser.error(f"no .pth files in {args.ckpt_dir}")
    logger.info("%d checkpoints", len(paths))

    rows = []
    for path in paths:
        load_checkpoint(model, path)
        final, best = probe_once(
            encode(model, train_loader, smell_key, device),
            encode(model, test_loader, smell_key, device),
            n_classes, args.epochs, device,
        )
        rows.append({"epoch": epoch_of(path), "final": final, "best": best})
        logger.info("epoch %3d  final %6.2f  best %6.2f", epoch_of(path), final, best)

    top = sorted(rows, key=lambda r: -r["final"])[:5]
    logger.info("top 5 by final-epoch: %s", [(r["epoch"], round(r["final"], 2)) for r in top])

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, indent=2))
        logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
