"""Split and label integrity.

These need the dataset. Point ``NYS_DATA_ROOT`` at it (or accept the default)
and they run; otherwise they skip.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from nys.data.dataset import _fit_length, paths_for
from nys.data.labels import SCENE_TO_IDX, load_labels
from nys.data.splits import load_split, split_global_id

ROOT = Path(os.environ.get("NYS_DATA_ROOT", "data/new-york-smells"))
needs_data = pytest.mark.skipif(
    not (ROOT / "splits.json").exists(), reason=f"no dataset at {ROOT}; set NYS_DATA_ROOT"
)


# -- pure functions, no data needed ---------------------------------------


def test_global_id_parsing_survives_underscores_in_the_session():
    assert split_global_id("2025-04-28_17-30-00_5_2") == ("2025-04-28_17-30-00", 5, 2)


def test_fit_length_truncates_and_pads_by_edge_repetition():
    arr = np.arange(20 * 32).reshape(20, 32)
    assert _fit_length(arr, 14).shape == (14, 32)
    short = np.arange(3 * 32).reshape(3, 32)
    padded = _fit_length(short, 14)
    assert padded.shape == (14, 32)
    np.testing.assert_array_equal(padded[3:], np.tile(short[-1], (11, 1)))


def test_paths_follow_the_released_layout():
    p = paths_for(Path("/data"), "2025-04-28_17-30-00_5_2")
    assert p.rgb == Path("/data/2025-04-28_17-30-00/rgb/5_rgb.png")
    assert p.smellprint.name == "5_smellprint.npy"
    assert p.metadata.name == "sample_5.json"


# -- against the released data --------------------------------------------


@needs_data
def test_objectlevel_split_has_the_published_sizes_and_no_leakage():
    split = load_split(ROOT, "objectlevel")
    assert (split.n_train, split.n_test) == (5868, 1036)
    assert split.object_leakage() == 0


@needs_data
def test_objectlevel_ids_are_not_sorted():
    """Order is load-bearing: the N=933 gallery is a positional carve-out.

    `splits.json` ships its ids in the order the gallery was drawn from, so
    this pins that order against a well-meaning reformat.
    """
    split = load_split(ROOT, "objectlevel")
    assert split.test_ids != sorted(split.test_ids)


@needs_data
def test_session_split_holds_out_whole_sessions():
    split = load_split(ROOT, "session")
    train_sessions = {split_global_id(g)[0] for g in split.train_ids}
    test_sessions = {split_global_id(g)[0] for g in split.test_ids}
    assert not train_sessions & test_sessions


@needs_data
def test_splits_are_disjoint():
    for name in ("objectlevel", "session"):
        split = load_split(ROOT, name)
        assert not set(split.train_ids) & set(split.test_ids), name


@needs_data
@pytest.mark.parametrize(
    # The paper's chance column is rounded to one decimal: 100/49 = 2.04 -> 2.0,
    # 100/51 = 1.96 -> 1.9 (rounded down in the paper).
    "task,n_classes,published_chance", [("scene", 8, 12.5), ("object", 49, 2.0), ("material", 51, 1.9)]
)
def test_label_counts_match_the_published_chance_rates(task, n_classes, published_chance):
    split = load_split(ROOT, "objectlevel")
    labels = load_labels(ROOT, task, split.train_ids + split.test_ids)
    assert labels.n_classes == n_classes
    assert abs(labels.chance() - published_chance) < 0.1


@needs_data
def test_scene_labels_use_the_frozen_ordering():
    split = load_split(ROOT, "objectlevel")
    labels = load_labels(ROOT, "scene", split.train_ids)
    assert labels.classes == [n for n, _ in sorted(SCENE_TO_IDX.items(), key=lambda kv: kv[1])]
    assert set(labels.by_global_id.values()) <= set(range(8))


# -- parquet layout --------------------------------------------------------

PARQUET_ROOT = Path(os.environ.get("NYS_PARQUET_ROOT", "data/nys-parquet"))
needs_parquet = pytest.mark.skipif(
    not any(PARQUET_ROOT.glob("*/*.parquet")),
    reason=f"no parquet config at {PARQUET_ROOT}; set NYS_PARQUET_ROOT",
)


@needs_parquet
def test_parquet_is_the_default_layout_when_present():
    from nys.data.parquet import ParquetStore, open_store

    assert isinstance(open_store(PARQUET_ROOT), ParquetStore)


@needs_data
@needs_parquet
def test_both_layouts_yield_identical_samples():
    """The parquet repack must be a faithful copy, not merely a similar one."""
    import numpy as np

    from nys.data.dataset import SmellDataset

    kwargs = dict(split="objectlevel", mode="test", raw_length=14)
    files = SmellDataset(ROOT, source="files", **kwargs)
    parquet = SmellDataset(PARQUET_ROOT, source="parquet", norm_stats=files.stats, **kwargs)

    assert files.ids == parquet.ids
    for index in (0, len(files) // 2, len(files) - 1):
        a, b = files[index], parquet[index]
        assert a["global_id"] == b["global_id"]
        np.testing.assert_array_equal(a["raw"].numpy(), b["raw"].numpy())
        np.testing.assert_array_equal(a["smellprint"].numpy(), b["smellprint"].numpy())
        # Same PNG bytes in, same tensor out.
        np.testing.assert_array_equal(a["image"].numpy(), b["image"].numpy())
