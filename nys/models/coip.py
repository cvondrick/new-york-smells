"""COIP: Contrastive Olfaction-Image Pretraining.

Two towers projecting into a shared L2-normalised embedding space.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ..config import ModelConfig
from .image import ImageEncoder
from .smell import build_smell_encoder


class COIP(nn.Module):
    def __init__(
        self,
        smell_encoder: str = "transformer",
        embed_dim: int = 128,
        pretrained: bool = True,
        vision_frozen: bool = False,
        seq_len: int = 28,
        n_sensors: int = 32,
    ) -> None:
        super().__init__()
        self.image_encoder = ImageEncoder(embed_dim=embed_dim, pretrained=pretrained)
        self.smell_encoder = build_smell_encoder(
            smell_encoder, embed_dim=embed_dim, seq_len=seq_len, n_sensors=n_sensors
        )
        self.smell_encoder_name = smell_encoder
        self.embed_dim = embed_dim
        self.vision_frozen = vision_frozen
        if vision_frozen:
            self.image_encoder.freeze()

    @classmethod
    def from_config(cls, cfg: ModelConfig, seq_len: int = 28) -> "COIP":
        return cls(
            smell_encoder=cfg.smell_encoder,
            embed_dim=cfg.embed_dim,
            pretrained=cfg.pretrained,
            vision_frozen=cfg.vision_frozen,
            seq_len=seq_len,
            n_sensors=cfg.n_sensors,
        )

    def forward(
        self, image: torch.Tensor, smell: torch.Tensor, return_penultimate: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.image_encoder(image, return_penultimate=return_penultimate),
            self.smell_encoder(smell, return_penultimate=return_penultimate),
        )

    def encode_smell(self, smell: torch.Tensor, return_penultimate: bool = False) -> torch.Tensor:
        return self.smell_encoder(smell, return_penultimate=return_penultimate)

    def encode_image(self, image: torch.Tensor, return_penultimate: bool = False) -> torch.Tensor:
        return self.image_encoder(image, return_penultimate=return_penultimate)


# --------------------------------------------------------------------------
# Checkpoint I/O
# --------------------------------------------------------------------------

#: The released checkpoints were saved from a ``nn.DataParallel``-wrapped model
#: whose towers carry direction-style names, so their keys look like
#: ``encoder.module.image_to_smell.layer1.0.conv1.weight``. These patterns map
#: them onto this repo's module names.
_LEGACY_PATTERNS = (
    (re.compile(r"^encoder\.(module\.)?image_to_smell\.(fc\.)"), r"image_encoder.backbone.\2"),
    (re.compile(r"^encoder\.(module\.)?image_to_smell\.l2norm\."), "image_encoder.l2norm."),
    (re.compile(r"^encoder\.(module\.)?image_to_smell\."), "image_encoder.backbone."),
    (re.compile(r"^encoder\.(module\.)?smell_to_image\."), "smell_encoder."),
)


def remap_legacy_keys(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Rewrite released-checkpoint keys onto this repo's module names.

    A state dict already in this repo's layout passes through unchanged.
    """
    out: dict[str, Any] = {}
    for key, value in state_dict.items():
        new_key = key
        for pattern, replacement in _LEGACY_PATTERNS:
            new_key, n = pattern.subn(replacement, key)
            if n:
                break
        out[new_key] = value
    return out


def load_checkpoint(
    model: COIP, path: str | Path, strict: bool = False, map_location: str = "cpu"
) -> dict[str, Any]:
    """Load a checkpoint written by this repo or by the original training runs.

    Returns a report describing what matched, so callers can check the load
    before trusting the model rather than evaluating one that is half at init.
    """
    blob = torch.load(path, map_location=map_location, weights_only=False)
    state = blob.get("model", blob) if isinstance(blob, dict) else blob
    remapped = remap_legacy_keys(state)

    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(remapped.keys())
    missing = sorted(model_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_keys)

    model.load_state_dict({k: v for k, v in remapped.items() if k in model_keys}, strict=strict)
    return {
        "path": str(path),
        "epoch": blob.get("epoch") if isinstance(blob, dict) else None,
        "n_loaded": len(model_keys & ckpt_keys),
        "missing": missing,
        "unexpected": unexpected,
        "legacy": any(k.startswith("encoder.") for k in state),
    }


def save_checkpoint(
    model: COIP,
    path: str | Path,
    epoch: int,
    optimizer: torch.optim.Optimizer | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob: dict[str, Any] = {
        "model": model.state_dict(),
        "epoch": epoch,
        "smell_encoder": model.smell_encoder_name,
        "embed_dim": model.embed_dim,
    }
    if optimizer is not None:
        blob["optimizer"] = optimizer.state_dict()
    if extra:
        blob.update(extra)
    torch.save(blob, path)
