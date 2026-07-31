"""Release-artifact loading.

These exercise the local path, so they run without network access. The Hub path
differs only in where the file comes from.
"""

from __future__ import annotations

import pytest
import torch

from nys.models import COIP, from_pretrained, save_checkpoint
from nys.models.pretrained import AVAILABLE, checkpoint_path


def test_released_encoders_are_the_four_in_the_registry():
    from nys.models import SMELL_ENCODER_REGISTRY
    assert set(AVAILABLE) == set(SMELL_ENCODER_REGISTRY)


def test_unknown_encoder_is_rejected_before_any_download():
    with pytest.raises(ValueError, match="unknown encoder"):
        checkpoint_path("lstm")


def test_round_trip_through_a_local_file(tmp_path):
    model = COIP(smell_encoder="mlp", embed_dim=128, pretrained=False, seq_len=28)
    path = tmp_path / "mlp.pth"
    save_checkpoint(model, path, epoch=240, extra={"seq_len": 28, "smell_encoder": "mlp"})

    loaded = from_pretrained("mlp", path=path)
    assert loaded.smell_encoder_name == "mlp"
    assert not loaded.training  # from_pretrained returns an eval-mode model
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, loaded.state_dict()[key])


def test_incomplete_checkpoint_raises_instead_of_returning_a_half_model(tmp_path):
    """A missing tensor must raise, not leave that parameter at its init."""
    model = COIP(smell_encoder="mlp", embed_dim=128, pretrained=False, seq_len=28)
    state = model.state_dict()
    del state["smell_encoder.backbone.0.weight"]
    path = tmp_path / "broken.pth"
    torch.save({"model": state, "smell_encoder": "mlp", "seq_len": 28, "embed_dim": 128}, path)

    with pytest.raises(RuntimeError, match="half-initialised"):
        from_pretrained("mlp", path=path)
