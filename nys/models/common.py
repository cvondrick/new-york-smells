"""Shared model pieces."""

from __future__ import annotations

import torch
import torch.nn as nn


class L2Norm(nn.Module):
    """L2 normalisation along dim 1.

    Written out rather than calling ``F.normalize``, which clamps the
    denominator at 1e-12. The difference is immaterial for real embeddings, but
    writing the division plainly gives bit-exact parity with the released
    checkpoints, which is what this module is for.
    """

    def __init__(self, power: int = 2) -> None:
        super().__init__()
        self.power = power

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(self.power).sum(1, keepdim=True).pow(1.0 / self.power)
        return x.div(norm)

    def extra_repr(self) -> str:
        return f"power={self.power}"
