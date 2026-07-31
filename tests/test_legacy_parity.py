"""The reproduction gate.

The released checkpoints must load into these modules tensor-for-tensor and
reproduce the published Table 1 metrics. That is the standard this repo holds
itself to, and it is checked here rather than asserted in prose.

Set ``NYS_LEGACY_CKPT`` to run the end-to-end half; the key-remapping half runs
anywhere.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from nys.models import COIP, load_checkpoint, remap_legacy_keys

CKPT = os.environ.get("NYS_LEGACY_CKPT")
needs_ckpt = pytest.mark.skipif(not (CKPT and Path(CKPT).exists()),
                                reason="set NYS_LEGACY_CKPT to a released checkpoint")


def test_remap_handles_dataparallel_and_direction_names():
    legacy = {
        "encoder.module.image_to_smell.conv1.weight": 1,
        "encoder.module.image_to_smell.fc.weight": 2,
        "encoder.module.image_to_smell.l2norm.dummy": 3,
        "encoder.module.smell_to_image.cls_token": 4,
        "encoder.image_to_smell.layer1.0.conv1.weight": 5,
    }
    assert remap_legacy_keys(legacy) == {
        "image_encoder.backbone.conv1.weight": 1,
        "image_encoder.backbone.fc.weight": 2,
        "image_encoder.l2norm.dummy": 3,
        "smell_encoder.cls_token": 4,
        "image_encoder.backbone.layer1.0.conv1.weight": 5,
    }


def test_remap_leaves_modern_keys_alone():
    modern = {"image_encoder.backbone.conv1.weight": 1, "smell_encoder.output_proj.weight": 2}
    assert remap_legacy_keys(modern) == modern


@needs_ckpt
def test_every_legacy_tensor_finds_a_home():
    """398 of 398, so no parameter is left at its initialisation."""
    model = COIP(smell_encoder="transformer", embed_dim=128, pretrained=False, seq_len=28)
    report = load_checkpoint(model, CKPT)
    assert report["legacy"] is True
    assert report["missing"] == []
    # The only extras are a `penultimate_proj` the contrastive objective never
    # trained; this repo reads the CLS state instead. See models/smell.py.
    assert all("penultimate_proj" in k for k in report["unexpected"])
    assert report["n_loaded"] == 398


@needs_ckpt
@pytest.mark.skipif(
    not (Path(os.environ.get("NYS_DATA_ROOT", "data/new-york-smells")) / "splits.json").exists(),
    reason="needs the dataset",
)
def test_reproduces_published_retrieval():
    """Published: mean 104.0, R@5 16.5, R@20 43.1. We require mean rank within 5%."""
    from nys.config import Config
    from nys.evaluation.retrieval import evaluate

    cfg = Config()
    cfg.data.root = os.environ.get("NYS_DATA_ROOT", "data/new-york-smells")
    cfg.data.num_workers = 8
    metrics = evaluate(cfg, CKPT)

    assert metrics.n_queries == 933
    assert abs(metrics.mean_rank - 104.0) / 104.0 < 0.05
    assert abs(metrics.recall[5] - 16.5) < 2.0
    assert abs(metrics.recall[20] - 43.1) < 3.0


@needs_ckpt
def test_checkpoint_roundtrips_through_save_and_load(tmp_path):
    from nys.models import save_checkpoint

    model = COIP(smell_encoder="transformer", embed_dim=128, pretrained=False, seq_len=28)
    load_checkpoint(model, CKPT)
    before = {k: v.clone() for k, v in model.state_dict().items()}

    save_checkpoint(model, tmp_path / "ck.pth", epoch=1)
    fresh = COIP(smell_encoder="transformer", embed_dim=128, pretrained=False, seq_len=28)
    report = load_checkpoint(fresh, tmp_path / "ck.pth")
    assert report["missing"] == [] and report["unexpected"] == []
    for key, value in fresh.state_dict().items():
        torch.testing.assert_close(value, before[key])
