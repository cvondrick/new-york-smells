"""Convert training checkpoints into release artifacts.

    python scripts/export_checkpoints.py --ckpt-root RUNS \
        --out dist/checkpoints --selection results/best_checkpoints.json

A training checkpoint is ~293 MB, of which 191 MB is optimizer state and 6 MB is
the CMC memory bank -- both needed to resume a run, neither needed to use the
model. Dropping them and remapping the keys onto this repo's module names leaves
~96 MB of weights that `nys.models.load_checkpoint` reads directly.

The original argparse Namespace is preserved under `legacy_opt`, so the training
configuration travels with the weights.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from nys.models import COIP, remap_legacy_keys

ENCODERS = {
    "transformer": "Transformer",
    "cnn": "CNN",
    "mlp": "MLP",
    "smellprint": "SmellprintMLP",
}


def find_run_dir(root: Path, tag: str) -> Path:
    matches = [d for d in root.iterdir() if d.is_dir() and f"comment{tag}_optim" in d.name]
    if len(matches) != 1:
        raise SystemExit(f"expected exactly one run dir for {tag!r}, found {len(matches)}")
    return matches[0]


def export(src: Path, dst: Path, encoder: str, seq_len: int, note: str) -> dict:
    blob = torch.load(src, map_location="cpu", weights_only=False)
    state = remap_legacy_keys(blob["model"])

    # Verify against a real model before writing, so a bad export fails here
    # rather than in someone else's training run.
    model = COIP(smell_encoder=encoder, embed_dim=128, pretrained=False, seq_len=seq_len)
    wanted = set(model.state_dict())
    missing = sorted(wanted - set(state))
    if missing:
        raise SystemExit(f"{src}: {len(missing)} params missing after remap: {missing[:5]}")
    kept = {k: v for k, v in state.items() if k in wanted}
    model.load_state_dict(kept, strict=True)

    legacy_opt = blob.get("opt")
    out = {
        "model": kept,
        "epoch": blob.get("epoch"),
        "smell_encoder": encoder,
        "embed_dim": 128,
        "seq_len": seq_len,
        "split": "objectlevel",
        "selection": note,
        "legacy_opt": vars(legacy_opt) if legacy_opt is not None else None,
        "source": str(src),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    return {
        "encoder": encoder,
        "file": str(dst),
        "epoch": blob.get("epoch"),
        "selection": note,
        "n_tensors": len(kept),
        "mb": round(dst.stat().st_size / 1e6, 1),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt-root", required=True,
                   help="directory holding one run subdirectory per encoder")
    p.add_argument("--out", default="dist/checkpoints")
    p.add_argument("--selection", required=True,
                   help="JSON mapping encoder -> the epoch to release")
    p.add_argument("--seq-len", type=int, default=28)
    args = p.parse_args()

    root, out = Path(args.ckpt_root), Path(args.out)
    best = json.loads(Path(args.selection).read_text())

    manifest = []
    for encoder, tag in ENCODERS.items():
        if encoder not in best:
            continue
        run = find_run_dir(root, tag)
        epoch = int(best[encoder])
        manifest.append(export(
            run / f"ckpt_epoch_{epoch}.pth",
            out / encoder / "model.pth",
            encoder, args.seq_len,
            f"epoch {epoch}",
        ))

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    total = sum(m["mb"] for m in manifest)
    for m in manifest:
        print(f"{m['encoder']:12s} {Path(m['file']).name:10s} epoch {str(m['epoch']):>3}  "
              f"{m['n_tensors']:3d} tensors  {m['mb']:6.1f} MB")
    print(f"\n{len(manifest)} files, {total:.0f} MB total -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
