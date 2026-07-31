"""Fetch the dataset from the Hugging Face Hub.

The dataset ships in two layouts, and the parquet configs are the default here:
they carry the same content in 31 files rather than 34,970, and download in
minutes.

    python -m nys.data.download --root data/new-york-smells
    python -m nys.data.download --root data/new-york-smells --layout olfaction
    python -m nys.data.download --root data/new-york-smells --layout files

``olfaction`` is 44 MB and carries no images -- enough for linear probing and
the recognition tables, not for retrieval. ``files`` fetches the per-session
tree, which is the only source for depth, the RealSense stream and the
precomputed CLIP features; combine it with ``--modalities``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO_ID = "cvlab/new-york-smells"

#: Everything the code in this repo actually opens.
TRAINING_MODALITIES = ("rgb", "smellprint_npy", "sample_raw", "baseline_raw", "sample_metadata")
#: Shipped with the dataset but unused here: depth, depth_raw, rs_rgb, clip_features.
ALL_MODALITIES = TRAINING_MODALITIES + ("rs_rgb", "depth", "depth_raw", "smellprint", "clip_features")

#: Top-level files: splits, label sets, taxonomy, dataset card. Needed by every
#: layout -- splits and labels are always read from these, never from parquet
#: columns, so that the load-bearing id order in splits.json stays authoritative.
TOP_LEVEL_PATTERNS = ("*.json", "*.jsonl", "*.txt", "object_labels/*", "README*", "LICENSE")

#: Parquet configs on the Hub. `default` carries the images; `olfaction` does not.
LAYOUTS = ("default", "olfaction", "files")


def build_allow_patterns(modalities: tuple[str, ...]) -> list[str]:
    patterns = list(TOP_LEVEL_PATTERNS)
    patterns.append("*/session_info.json")
    for modality in modalities:
        patterns.append(f"*/{modality}/*")
    return patterns


def download(
    root: str | Path,
    modalities: tuple[str, ...] = TRAINING_MODALITIES,
    revision: str | None = None,
    max_workers: int = 8,
    layout: str = "default",
) -> Path:
    from huggingface_hub import snapshot_download

    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")

    if layout == "files":
        patterns = build_allow_patterns(modalities)
    else:
        patterns = list(TOP_LEVEL_PATTERNS) + [f"{layout}/*"]

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=revision,
        local_dir=str(root),
        allow_patterns=patterns,
        max_workers=max_workers,
    )
    return Path(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/new-york-smells", help="where to put the dataset")
    parser.add_argument(
        "--modalities",
        default="training",
        help="'training' (default, what this repo reads), 'all', or a comma-separated list",
    )
    parser.add_argument("--revision", default=None, help="git revision of the dataset repo")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument(
        "--layout", default="default", choices=LAYOUTS,
        help="'default' (parquet with images), 'olfaction' (parquet, 44 MB, no "
             "images), or 'files' (the per-session tree, ~35k files)",
    )
    args = parser.parse_args(argv)

    if args.modalities == "training":
        modalities = TRAINING_MODALITIES
    elif args.modalities == "all":
        modalities = ALL_MODALITIES
    else:
        modalities = tuple(m.strip() for m in args.modalities.split(",") if m.strip())
        unknown = set(modalities) - set(ALL_MODALITIES)
        if unknown:
            parser.error(f"unknown modalities: {sorted(unknown)}; known: {sorted(ALL_MODALITIES)}")

    path = download(args.root, modalities, args.revision, args.max_workers, args.layout)
    print(f"dataset at {path}")
    if args.layout == "files":
        print(f"layout: per-session tree; modalities: {', '.join(modalities)}")
    else:
        print(f"layout: {args.layout} (parquet)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
