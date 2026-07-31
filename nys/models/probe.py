"""Linear probe head.

A single ``Linear(embed_dim, n_classes)`` on a frozen representation -- no
hidden layer, no batchnorm -- so that accuracy measures what is linearly
decodable from the representation itself rather than what the head can learn.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LinearProbe(nn.Module):
    def __init__(self, in_features: int, n_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_features, n_classes)
        nn.init.normal_(self.fc.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.fc.bias)
        self.in_features = in_features
        self.n_classes = n_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)
