"""The dataset.

``SmellDataset`` is the one dataset class: a sample is an (image, smell) pair
plus an optional class label, for every task and every arm.

Two layouts are supported, chosen by ``source`` and identical in what they
yield. The default is the Hub's parquet configs, which pack the whole dataset
into 31 files::

    <root>/default/{train,test}-*.parquet      image + sensors + labels
    <root>/olfaction/{train,test}-*.parquet    sensors + labels, 44 MB

The per-session tree is the fallback, and is the only source for ``depth/``,
``depth_raw/``, ``rs_rgb/`` and ``clip_features/``, none of which this code
reads::

    <root>/<session>/rgb/{i}_rgb.png
    <root>/<session>/smellprint_npy/{i}_smellprint.npy
    <root>/<session>/sample_raw/{i}_sample.npy        (T_s, 32)
    <root>/<session>/baseline_raw/{i}_baseline.npy    (T_b, 32)
    <root>/<session>/sample_metadata/sample_{i}.json

Splits and labels always come from ``splits.json`` and the label files, whichever
layout supplies the samples -- see `nys/data/parquet.py` for why.

Behaviour worth knowing:

* The train transform augments with a horizontal flip; the eval transform is
  deterministic, so a metric depends only on the weights it was measured with.
* Raw sequences shorter than ``raw_length`` are padded by repeating the final
  timestep, keeping every sample in the split at a common length.
* Class balancing draws from a seeded RNG, so a balanced run repeats exactly.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from . import parquet as parquet_mod
from . import stats as stats_mod
from .labels import LabelSet, load_labels
from .splits import Split, load_split, split_global_id

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(train: bool, image_size: int = 224, resize_size: int = 256):
    ops = [transforms.Resize(resize_size), transforms.CenterCrop(image_size)]
    if train:
        ops.append(transforms.RandomHorizontalFlip())
    ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(ops)


@dataclass(frozen=True)
class SamplePaths:
    rgb: Path
    smellprint: Path
    sample_raw: Path
    baseline_raw: Path
    metadata: Path

    def complete(self) -> bool:
        return all(p.exists() for p in (self.rgb, self.smellprint, self.sample_raw, self.baseline_raw))


def paths_for(root: Path, global_id: str) -> SamplePaths:
    session, idx, _ = split_global_id(global_id)
    base = root / session
    return SamplePaths(
        rgb=base / "rgb" / f"{idx}_rgb.png",
        smellprint=base / "smellprint_npy" / f"{idx}_smellprint.npy",
        sample_raw=base / "sample_raw" / f"{idx}_sample.npy",
        baseline_raw=base / "baseline_raw" / f"{idx}_baseline.npy",
        metadata=base / "sample_metadata" / f"sample_{idx}.json",
    )


def _fit_length(arr: np.ndarray, length: int) -> np.ndarray:
    """Truncate to ``length`` timesteps, or pad by repeating the last row."""
    if arr.shape[0] >= length:
        return arr[:length]
    pad = np.repeat(arr[-1:], length - arr.shape[0], axis=0)
    return np.concatenate([arr, pad], axis=0)


class SmellDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str | Split = "objectlevel",
        mode: str = "train",
        raw_length: int = 14,
        task: str | None = None,
        balance_categories: bool = False,
        image_size: int = 224,
        resize_size: int = 256,
        norm_stats: stats_mod.NormStats | None = None,
        seed: int = 0,
        load_image: bool = True,
        source: str = "auto",
    ) -> None:
        if mode not in {"train", "test"}:
            raise ValueError(f"mode must be 'train' or 'test', got {mode!r}")
        self.root = Path(root)
        self.mode = mode
        self.raw_length = raw_length
        self.task = task
        # Linear probing reads the smell tower only; decoding the paired PNG for
        # every sample would dominate its runtime for nothing.
        self.load_image = load_image

        self.split = split if isinstance(split, Split) else load_split(self.root, split)
        ids = self.split.train_ids if mode == "train" else self.split.test_ids

        self._array_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        # Either the per-session tree or the Hub's parquet configs; see
        # `nys/data/parquet.py`. Splits and labels come from their own files
        # either way, so the two layouts are semantically identical.
        self.store = parquet_mod.open_store(self.root, source)

        # Resolve availability up front, so a partial copy of the dataset
        # reports a sample count here instead of failing inside a worker.
        self.paths = {gid: paths_for(self.root, gid) for gid in ids}
        usable = [gid for gid in ids if self.store.has(gid)]
        self.n_dropped_missing = len(ids) - len(usable)

        self.labels: LabelSet | None = None
        if task is not None:
            self.labels = load_labels(self.root, task, usable)
            before = len(usable)
            usable = [gid for gid in usable if self.labels.get(gid) is not None]
            self.n_dropped_unlabeled = before - len(usable)
        else:
            self.n_dropped_unlabeled = 0

        self.ids = usable
        # `sample_ids` may contain duplicates from balancing; `ids` never does.
        self.sample_ids = list(usable)
        if balance_categories and mode == "train" and self.labels is not None:
            self.sample_ids = self._balance(self.sample_ids, seed)

        self.transform = build_transform(
            train=(mode == "train"), image_size=image_size, resize_size=resize_size
        )
        self.stats = norm_stats or self._stats_from_train()

    # -- construction helpers ---------------------------------------------

    def _balance(self, ids: list[str], seed: int) -> list[str]:
        """Oversample minority classes with replacement, up to the majority count."""
        assert self.labels is not None
        rng = random.Random(seed)
        by_class: dict[int, list[str]] = {}
        for gid in ids:
            by_class.setdefault(self.labels.by_global_id[gid], []).append(gid)
        target = max(len(v) for v in by_class.values())
        out = list(ids)
        for members in by_class.values():
            deficit = target - len(members)
            if deficit > 0:
                out.extend(rng.choices(members, k=deficit))
        return out

    def _raw_arrays(self, global_id: str) -> tuple[np.ndarray, np.ndarray]:
        """The (2T, S) sensor matrix and the (S,) smellprint, memoised.

        The whole split's arrays are ~50 MB, so keeping them resident costs
        little and saves three file reads per sample per epoch. That matters for
        the end-to-end probing arm, where the image tower is never touched and
        disk I/O would otherwise dominate.
        """
        cached = self._array_cache.get(global_id)
        if cached is not None:
            return cached
        sample_raw, baseline_raw, smellprint = self.store.arrays(global_id)
        baseline = _fit_length(baseline_raw, self.raw_length)
        sample = _fit_length(sample_raw, self.raw_length)
        out = (np.concatenate([baseline, sample], axis=0), smellprint)
        self._array_cache[global_id] = out
        return out

    def _stats_from_train(self) -> stats_mod.NormStats:
        train_ids = [g for g in self.split.train_ids if self.store.has(g)]

        def loader(gid: str) -> tuple[np.ndarray, np.ndarray]:
            # Statistics always come from train, even when this is the test split.
            sample_raw, baseline_raw, smellprint = self.store.arrays(gid)
            baseline = _fit_length(baseline_raw, self.raw_length)
            sample = _fit_length(sample_raw, self.raw_length)
            return np.concatenate([baseline, sample], axis=0), smellprint

        return stats_mod.load_or_compute(
            self.root, self.split.name, train_ids, self.raw_length, loader
        )

    # -- Dataset protocol --------------------------------------------------

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        gid = self.sample_ids[index]

        raw, smellprint = self._raw_arrays(gid)
        raw = (raw - self.stats.raw_mean) / self.stats.raw_std
        smellprint = (smellprint - self.stats.smellprint_mean) / self.stats.smellprint_std

        if self.load_image:
            with self.store.image(gid) as img:
                image = self.transform(img.convert("RGB"))
        else:
            image = torch.empty(0)

        session, sample_idx, object_idx = split_global_id(gid)
        item: dict[str, Any] = {
            "image": image,
            "raw": torch.from_numpy(np.ascontiguousarray(raw)).float(),
            "smellprint": torch.from_numpy(np.ascontiguousarray(smellprint)).float(),
            "index": index,
            "global_id": gid,
            "session": session,
            "object_idx": object_idx,
            "rgb_path": self.store.image_ref(gid),
        }
        item["label"] = -1 if self.labels is None else self.labels.by_global_id[gid]
        return item

    # -- convenience -------------------------------------------------------

    def smell_input(self, batch: dict[str, Any], kind: str) -> torch.Tensor:
        return batch["smellprint"] if kind == "smellprint" else batch["raw"]

    @property
    def seq_len(self) -> int:
        """Timesteps in the raw tensor: baseline + sample."""
        return 2 * self.raw_length

    def describe(self) -> str:
        parts = [
            f"{self.mode}: {len(self.ids)} samples",
            f"split={self.split.name}",
            f"seq_len={self.seq_len}",
        ]
        if len(self.sample_ids) != len(self.ids):
            parts.append(f"balanced to {len(self.sample_ids)}")
        if self.labels is not None:
            parts.append(f"task={self.task} ({self.labels.n_classes} classes)")
        if self.n_dropped_missing:
            parts.append(f"dropped {self.n_dropped_missing} with missing files")
        if self.n_dropped_unlabeled:
            parts.append(f"dropped {self.n_dropped_unlabeled} unlabeled")
        return ", ".join(parts)
