"""Image tower: ResNet-50 -> Linear(2048, embed_dim) -> L2.

Built on torchvision's ``resnet50`` so the backbone is a standard, auditable
implementation with ImageNet weights one import away. Its state dict is
key-compatible with the released COIP checkpoints, which load without a
compatibility shim; `tests/test_legacy_parity.py` asserts that.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50

from .common import L2Norm


class ImageEncoder(nn.Module):
    def __init__(self, embed_dim: int = 128, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet50(weights=weights)
        self.feature_dim = backbone.fc.in_features  # 2048
        # Replace the 1000-way ImageNet head with the projection.
        backbone.fc = nn.Linear(self.feature_dim, embed_dim)
        self.backbone = backbone
        self.l2norm = L2Norm(2)

    def forward(self, x: torch.Tensor, return_penultimate: bool = False) -> torch.Tensor:
        b = self.backbone
        x = b.relu(b.bn1(b.conv1(x)))
        x = b.maxpool(x)
        x = b.layer1(x)
        x = b.layer2(x)
        x = b.layer3(x)
        x = b.layer4(x)
        x = b.avgpool(x)
        x = torch.flatten(x, 1)
        if return_penultimate:
            # Pooled 2048-d feature, un-normalised: the projection and its L2
            # are exactly what `return_penultimate` is asking to skip.
            return x
        return self.l2norm(b.fc(x))

    def freeze(self) -> None:
        """Freeze everything but the projection, and pin BatchNorm to eval.

        Pinning BatchNorm matters as much as the ``requires_grad`` flags: left
        in train mode it would keep adapting its running statistics, so the
        tower would not be frozen in the sense that matters. Used by the
        'scratch' probing arm; contrastive pretraining trains the whole tower.
        """
        for name, p in self.backbone.named_parameters():
            if not name.startswith("fc."):
                p.requires_grad = False
        for m in self.backbone.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                m.weight.requires_grad_(False)
                m.bias.requires_grad_(False)

    def train(self, mode: bool = True) -> "ImageEncoder":
        super().train(mode)
        # If the backbone was frozen, keep its BatchNorm in eval regardless of
        # what the outer training loop asks for.
        frozen = not next(self.backbone.conv1.parameters()).requires_grad
        if frozen:
            for m in self.backbone.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self
