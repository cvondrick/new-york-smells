"""Shape, normalisation and determinism checks for the two towers.

These run without the dataset -- they only need torch.
"""

from __future__ import annotations

import pytest
import torch

from nys.losses import InfoNCE, MemoryBankCMC
from nys.models import COIP, build_smell_encoder
from nys.models.probe import LinearProbe

RAW_ENCODERS = ["transformer", "mlp", "cnn"]
SEQ_LEN, N_SENSORS, EMBED = 28, 32, 128


def _input_for(name: str, batch: int = 4) -> torch.Tensor:
    if name == "smellprint":
        return torch.randn(batch, N_SENSORS)
    return torch.randn(batch, SEQ_LEN, N_SENSORS)


@pytest.mark.parametrize("name", RAW_ENCODERS + ["smellprint"])
def test_smell_encoder_shape_and_norm(name):
    encoder = build_smell_encoder(name, embed_dim=EMBED, seq_len=SEQ_LEN, n_sensors=N_SENSORS)
    encoder.eval()
    out = encoder(_input_for(name))
    assert out.shape == (4, EMBED)
    torch.testing.assert_close(out.norm(dim=1), torch.ones(4), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name", RAW_ENCODERS + ["smellprint"])
def test_smell_encoder_deterministic_in_eval(name):
    encoder = build_smell_encoder(name, embed_dim=EMBED, seq_len=SEQ_LEN, n_sensors=N_SENSORS)
    encoder.eval()
    x = _input_for(name)
    with torch.no_grad():
        torch.testing.assert_close(encoder(x), encoder(x))


def test_unknown_encoder_is_rejected():
    with pytest.raises(ValueError, match="unknown smell encoder"):
        build_smell_encoder("lstm")


def test_transformer_rejects_sequences_past_max_len():
    encoder = build_smell_encoder("transformer", seq_len=SEQ_LEN)
    with pytest.raises(ValueError, match="exceeds positional encoding"):
        encoder(torch.randn(2, 64, N_SENSORS))


def test_coip_towers_share_an_embedding_space():
    model = COIP(smell_encoder="transformer", embed_dim=EMBED, pretrained=False, seq_len=SEQ_LEN)
    model.eval()
    with torch.no_grad():
        image_emb, smell_emb = model(torch.randn(2, 3, 224, 224), torch.randn(2, SEQ_LEN, N_SENSORS))
    assert image_emb.shape == smell_emb.shape == (2, EMBED)
    # Both L2-normalised, so a dot product is a cosine similarity in [-1, 1].
    sim = image_emb @ smell_emb.t()
    assert sim.abs().max() <= 1.0 + 1e-5


def test_vision_frozen_leaves_only_the_projection_trainable():
    model = COIP(pretrained=False, vision_frozen=True, seq_len=SEQ_LEN)
    trainable = {n for n, p in model.image_encoder.named_parameters() if p.requires_grad}
    assert trainable == {"backbone.fc.weight", "backbone.fc.bias"}


def test_penultimate_features_bypass_the_projection():
    model = COIP(smell_encoder="mlp", pretrained=False, seq_len=SEQ_LEN)
    model.eval()
    with torch.no_grad():
        out = model.encode_smell(torch.randn(3, SEQ_LEN, N_SENSORS), return_penultimate=True)
    assert out.shape[1] == 128  # the MLP trunk width, not necessarily embed_dim


def test_infonce_is_symmetric_and_minimal_at_identity():
    loss_fn = InfoNCE(temperature=0.07)
    emb = torch.nn.functional.normalize(torch.randn(8, EMBED), dim=1)
    aligned = loss_fn(emb, emb)["loss"]
    misaligned = loss_fn(emb, emb.roll(1, dims=0))["loss"]
    assert aligned < misaligned
    # Swapping the arguments must not change the value.
    other = torch.nn.functional.normalize(torch.randn(8, EMBED), dim=1)
    torch.testing.assert_close(loss_fn(emb, other)["loss"], loss_fn(other, emb)["loss"])


def test_infonce_rejects_mismatched_batches():
    with pytest.raises(ValueError, match="shape mismatch"):
        InfoNCE()(torch.randn(4, EMBED), torch.randn(5, EMBED))


def test_memory_bank_updates_and_stays_normalised():
    criterion = MemoryBankCMC(n_data=64, embed_dim=EMBED, k=16)
    emb = torch.nn.functional.normalize(torch.randn(8, EMBED), dim=1)
    index = torch.arange(8)
    before = criterion.memory_image[index].clone()
    out = criterion(emb, emb, index)
    after = criterion.memory_image[index]
    assert out["loss"].requires_grad is False or out["loss"].dim() == 0
    assert not torch.allclose(before, after)
    torch.testing.assert_close(after.norm(dim=1), torch.ones(8), rtol=1e-5, atol=1e-5)


def test_linear_probe_is_a_single_layer():
    probe = LinearProbe(EMBED, 8)
    assert probe(torch.randn(3, EMBED)).shape == (3, 8)
    assert len(list(probe.children())) == 1
