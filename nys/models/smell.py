"""Olfaction towers.

Four encoders. Three take the raw ``(B, 2T, 32)`` sensor matrix -- a
transformer over timesteps, a CNN over the matrix read as an image, and an MLP
over it flattened -- while ``smellprint`` takes the ``(B, 32)`` hand-crafted
feature. All end in ``Linear(*, embed_dim)`` followed by L2 normalisation, so
any of them drops into the joint embedding space unchanged.

They are registered in ``SMELL_ENCODER_REGISTRY`` and selected by name through
``model.smell_encoder``, so switching encoders is a config change.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import L2Norm

__all__ = ["build_smell_encoder", "SMELL_ENCODER_REGISTRY"]


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal encoding, added to the CLS-prefixed sequence."""

    def __init__(self, d_model: int, max_len: int = 32) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.size(1)
        if length > self.pe.size(1):
            raise ValueError(
                f"sequence length {length} exceeds positional encoding max_len {self.pe.size(1)}; "
                "raise max_len if you increase data.raw_length"
            )
        return x + self.pe[:, :length, :]


class SmellEncoderTransformer(nn.Module):
    """CLS token + 6-layer pre-norm transformer over timesteps (d_model = sensors)."""

    def __init__(
        self,
        embed_dim: int = 128,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 6,
        dim_ff: int = 128,
        dropout: float = 0.1,
        max_len: int = 32,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} must be divisible by n_heads {n_heads}")
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out_ln = nn.LayerNorm(d_model)
        # The penultimate feature is the LayerNormed CLS state itself, so
        # `return_penultimate=True` reads a representation the contrastive loss
        # actually shaped -- the same convention as the MLP and CNN encoders.
        self.output_proj = nn.Linear(d_model, embed_dim)
        self.l2norm = L2Norm(2)

    def forward(self, x: torch.Tensor, return_penultimate: bool = False) -> torch.Tensor:
        cls = self.cls_token.expand(x.size(0), 1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.pos_encoding(x)
        x = self.encoder(x)
        h = self.out_ln(x[:, 0])
        if return_penultimate:
            return F.normalize(h, p=2, dim=1)
        return self.l2norm(self.output_proj(h))


def _kaiming_(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class SmellEncoderMLP(nn.Module):
    """Flatten the (2T, 32) matrix and run three Linear/ReLU/LayerNorm blocks."""

    def __init__(self, embed_dim: int = 128, seq_len: int = 28, n_sensors: int = 32) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(seq_len * n_sensors, 128),
            nn.ReLU(inplace=True),
            nn.LayerNorm(128),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.LayerNorm(128),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.LayerNorm(128),
        )
        self.proj = nn.Sequential(nn.Linear(128, embed_dim), L2Norm(2))
        _kaiming_(self.backbone)
        _kaiming_(self.proj)

    def forward(self, x: torch.Tensor, return_penultimate: bool = False) -> torch.Tensor:
        h = self.backbone(x.reshape(x.size(0), -1))
        if return_penultimate:
            return F.normalize(h, p=2, dim=1)
        return self.proj(h)


class SmellEncoderCNN(nn.Module):
    """Treat the (2T, 32) matrix as a single-channel image."""

    def __init__(self, embed_dim: int = 128) -> None:
        super().__init__()
        def block(cin: int, cout: int) -> list[nn.Module]:
            return [
                nn.Conv2d(cin, cout, kernel_size=3, padding=1),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]

        self.backbone = nn.Sequential(
            *block(1, 32),
            *block(32, 64),
            *block(64, 64),
            *block(64, 128),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.proj = nn.Sequential(nn.Linear(128, embed_dim), L2Norm(2))
        _kaiming_(self)

    def forward(self, x: torch.Tensor, return_penultimate: bool = False) -> torch.Tensor:
        h = self.backbone(x.unsqueeze(1))
        if return_penultimate:
            return F.normalize(h, p=2, dim=1)
        return self.proj(h)


class SmellEncoderSmellprint(nn.Module):
    """MLP over the (32,) hand-crafted smellprint."""

    def __init__(self, embed_dim: int = 128, n_sensors: int = 32) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(n_sensors, 64),
            nn.ReLU(inplace=True),
            nn.LayerNorm(64),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.LayerNorm(64),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.LayerNorm(128),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.LayerNorm(128),
        )
        self.proj = nn.Sequential(nn.Linear(128, embed_dim), L2Norm(2))
        _kaiming_(self.backbone)
        _kaiming_(self.proj)

    def forward(self, x: torch.Tensor, return_penultimate: bool = False) -> torch.Tensor:
        h = self.backbone(x)
        if return_penultimate:
            return F.normalize(h, p=2, dim=1)
        return self.proj(h)


SMELL_ENCODER_REGISTRY = {
    "transformer": SmellEncoderTransformer,
    "mlp": SmellEncoderMLP,
    "cnn": SmellEncoderCNN,
    "smellprint": SmellEncoderSmellprint,
}


def build_smell_encoder(
    name: str, embed_dim: int = 128, seq_len: int = 28, n_sensors: int = 32
) -> nn.Module:
    if name not in SMELL_ENCODER_REGISTRY:
        raise ValueError(
            f"unknown smell encoder {name!r}; choose from {sorted(SMELL_ENCODER_REGISTRY)}"
        )
    if name == "transformer":
        # max_len must cover the CLS token plus every timestep.
        return SmellEncoderTransformer(
            embed_dim=embed_dim, d_model=n_sensors, max_len=max(32, seq_len + 1)
        )
    if name == "mlp":
        return SmellEncoderMLP(embed_dim=embed_dim, seq_len=seq_len, n_sensors=n_sensors)
    if name == "cnn":
        return SmellEncoderCNN(embed_dim=embed_dim)
    return SmellEncoderSmellprint(embed_dim=embed_dim, n_sensors=n_sensors)
