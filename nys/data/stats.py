"""Per-sensor normalisation statistics.

Computed over the **training split only** and reused for test, so that no test
statistic reaches the representation.

Computing them touches every training sample, so the result is cached to disk
under ``.nys_cache/``, keyed by the split, the sequence length and a digest of
the id list it was derived from. Any of those changing produces a new key rather
than a stale hit.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CACHE_DIRNAME = ".nys_cache"


@dataclass
class NormStats:
    raw_mean: np.ndarray  # (n_sensors,)
    raw_std: np.ndarray
    smellprint_mean: np.ndarray
    smellprint_std: np.ndarray

    def to_json(self) -> str:
        return json.dumps(
            {
                "raw_mean": self.raw_mean.tolist(),
                "raw_std": self.raw_std.tolist(),
                "smellprint_mean": self.smellprint_mean.tolist(),
                "smellprint_std": self.smellprint_std.tolist(),
            }
        )

    @classmethod
    def from_json(cls, text: str) -> "NormStats":
        blob = json.loads(text)
        return cls(
            raw_mean=np.asarray(blob["raw_mean"], dtype=np.float64),
            raw_std=np.asarray(blob["raw_std"], dtype=np.float64),
            smellprint_mean=np.asarray(blob["smellprint_mean"], dtype=np.float64),
            smellprint_std=np.asarray(blob["smellprint_std"], dtype=np.float64),
        )


def _cache_key(split_name: str, raw_length: int, train_ids: list[str]) -> str:
    digest = hashlib.sha1("\n".join(sorted(train_ids)).encode()).hexdigest()[:12]
    return f"stats_{split_name}_T{raw_length}_{digest}.json"


def compute_stats(
    root: str | Path, train_ids: list[str], raw_length: int, loader
) -> NormStats:
    """Accumulate mean/std per sensor channel over the training samples.

    ``loader`` supplies the arrays for one id: ``(raw (2T, S), smellprint (S,))``.
    """
    raw_chunks, sp_chunks = [], []
    for gid in train_ids:
        raw, smellprint = loader(gid)
        raw_chunks.append(raw)
        sp_chunks.append(smellprint)
    if not raw_chunks:
        raise ValueError("no training samples to compute statistics from")

    raw_all = np.concatenate(raw_chunks, axis=0)  # (N*2T, S)
    sp_all = np.stack(sp_chunks, axis=0)  # (N, S)
    return NormStats(
        raw_mean=raw_all.mean(axis=0),
        raw_std=_safe_std(raw_all.std(axis=0)),
        smellprint_mean=sp_all.mean(axis=0),
        smellprint_std=_safe_std(sp_all.std(axis=0)),
    )


def _safe_std(std: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Guard against a dead sensor producing a zero-variance channel."""
    std = np.asarray(std, dtype=np.float64).copy()
    std[std < eps] = 1.0
    return std


def load_or_compute(
    root: str | Path,
    split_name: str,
    train_ids: list[str],
    raw_length: int,
    loader,
    cache_dir: str | Path | None = None,
) -> NormStats:
    cache_dir = Path(cache_dir) if cache_dir else Path(root) / CACHE_DIRNAME
    path = cache_dir / _cache_key(split_name, raw_length, train_ids)
    if path.exists():
        return NormStats.from_json(path.read_text())

    stats = compute_stats(root, train_ids, raw_length, loader)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(stats.to_json())
    except OSError:
        # A read-only dataset dir is fine; we just recompute next time.
        pass
    return stats
