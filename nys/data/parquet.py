"""Read samples from the Hub's parquet configs instead of the per-file tree.

The dataset ships two layouts. The per-session directory tree is complete and
authoritative; the parquet configs hold the same samples packed into a handful
of files:

    olfaction   sensors, metadata and labels             44 MB, 2 files
    default     the above plus the full-resolution PNG   16 GB, 35 files

This module exposes whichever of those is present as a ``SampleStore``, so
``SmellDataset`` reads either layout without knowing which it got.

Splits and labels come from ``splits.json`` and the label files in both cases,
not from the parquet's own columns. The id *order* in ``splits.json`` is
load-bearing -- the N=933 retrieval gallery is a positional ``random_split``
over the test list -- and those files are four small downloads, so keeping a
single source for them keeps the two layouts exactly in step.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

#: Config directory -> whether it carries images.
CONFIGS = {"default": True, "olfaction": False}


class SampleStore(Protocol):
    """Where ``SmellDataset`` gets bytes from."""

    has_images: bool

    def has(self, global_id: str) -> bool: ...
    def arrays(self, global_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(sample_raw, baseline_raw, smellprint)``, unmodified."""
    def image(self, global_id: str) -> Image.Image: ...
    def image_ref(self, global_id: str) -> str: ...


def find_config(root: str | Path) -> str | None:
    """The parquet config under ``root``, preferring the one with images."""
    root = Path(root)
    for name, _ in sorted(CONFIGS.items(), key=lambda kv: not kv[1]):
        if any((root / name).glob("*.parquet")):
            return name
    return None


class ParquetStore:
    """Samples from a parquet config, indexed by ``global_id``.

    Arrow memory-maps the table, so the 16 GB image config costs page cache
    rather than resident memory, and a row is materialised only when asked for.
    """

    def __init__(self, root: str | Path, config: str | None = None) -> None:
        root = Path(root)
        config = config or find_config(root)
        if config is None:
            raise FileNotFoundError(
                f"no parquet config under {root}; expected {root}/default/*.parquet "
                f"or {root}/olfaction/*.parquet"
            )
        if config not in CONFIGS:
            raise ValueError(f"unknown config {config!r}; known: {sorted(CONFIGS)}")

        try:
            from datasets import load_dataset
        except ImportError as exc:  # pragma: no cover - dependency hint
            raise ImportError(
                "reading the parquet layout needs `datasets`; pip install datasets"
            ) from exc

        self.config = config
        self.has_images = CONFIGS[config]
        files = sorted(str(p) for p in (root / config).glob("*.parquet"))
        # One flat table: SmellDataset applies splits.json itself, so the
        # parquet's own train/test partitioning is not used here. ("all" is a
        # reserved split name in `datasets`, hence "full".)
        self._ds = load_dataset("parquet", data_files={"full": files}, split="full")

        # Column-wise access, not ``self._ds[i]``: materialising a whole row
        # decodes the image too, so reading a 4 KB sensor trace would drag 2 MB
        # of PNG with it. Linear probing never touches the image, and this keeps
        # it from paying for one.
        self._table = self._ds.data
        self._row = {gid: i for i, gid in enumerate(self._column("global_id"))}

    def _column(self, name: str):
        return self._table.column(name).to_pylist()

    def _cell(self, name: str, index: int):
        return self._table.column(name)[index].as_py()

    # -- SampleStore -------------------------------------------------------

    def has(self, global_id: str) -> bool:
        return global_id in self._row

    def arrays(self, global_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        i = self._row[global_id]
        return (
            np.asarray(self._cell("sample_raw", i), dtype=np.float64),
            np.asarray(self._cell("baseline_raw", i), dtype=np.float64),
            np.asarray(self._cell("smellprint_vector", i), dtype=np.float64),
        )

    def image(self, global_id: str) -> Image.Image:
        if not self.has_images:
            raise RuntimeError(
                f"the {self.config!r} config carries no images. Either load the "
                f"'default' config, or pass load_image=False."
            )
        value = self._cell("image", self._row[global_id])
        return Image.open(io.BytesIO(value["bytes"]))

    def image_ref(self, global_id: str) -> str:
        return self._cell("rgb_file_name", self._row[global_id])


class FileStore:
    """Samples from the per-session directory tree."""

    has_images = True

    def __init__(self, root: str | Path, raw_length: int = 14) -> None:
        from .dataset import paths_for  # local: dataset imports this module

        self.root = Path(root)
        self._paths_for = paths_for

    def _paths(self, global_id: str):
        return self._paths_for(self.root, global_id)

    def has(self, global_id: str) -> bool:
        return self._paths(global_id).complete()

    def arrays(self, global_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = self._paths(global_id)
        return np.load(p.sample_raw), np.load(p.baseline_raw), np.load(p.smellprint)

    def image(self, global_id: str) -> Image.Image:
        return Image.open(self._paths(global_id).rgb)

    def image_ref(self, global_id: str) -> str:
        return str(self._paths(global_id).rgb)


def open_store(root: str | Path, source: str = "auto") -> SampleStore:
    """Pick a layout.

    ``auto`` prefers parquet, which is what ``nys.data.download`` fetches by
    default. The per-session tree is used when no parquet config is present, and
    is the only source for depth, the RealSense stream and the precomputed CLIP
    features.
    """
    root = Path(root)
    if source == "files":
        return FileStore(root)
    if source == "parquet":
        return ParquetStore(root)
    if source != "auto":
        raise ValueError(f"source must be 'auto', 'files' or 'parquet', got {source!r}")

    return ParquetStore(root) if find_config(root) else FileStore(root)
