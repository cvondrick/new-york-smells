"""Contrastive objectives.

Two are available, selected with ``train.loss``:

``infonce``
    The paper's Eq. 1: a symmetric, in-batch InfoNCE with temperature 0.07.
    Negatives are the other pairs in the batch.
``memory_bank_cmc``
    CMC-style memory-bank NCE. Negatives are drawn from a bank holding an
    EMA-updated embedding for every sample in the dataset, so the objective
    sees ``nce_k`` negatives regardless of batch size.

The two are not equivalent, and both are supported end to end.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCE(nn.Module):
    r"""Symmetric in-batch InfoNCE.

    .. math::
        \mathcal{L} = \tfrac{1}{2}\left(
            \mathrm{CE}(I S^\top/\tau,\, \mathrm{arange}) +
            \mathrm{CE}(S I^\top/\tau,\, \mathrm{arange})\right)

    Inputs are expected L2-normalised, so the logits are cosine similarities.
    """

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(self, image_emb: torch.Tensor, smell_emb: torch.Tensor) -> dict[str, torch.Tensor]:
        if image_emb.shape != smell_emb.shape:
            raise ValueError(f"embedding shape mismatch: {image_emb.shape} vs {smell_emb.shape}")
        logits = image_emb @ smell_emb.t() / self.temperature
        targets = torch.arange(logits.size(0), device=logits.device)
        loss_i = F.cross_entropy(logits, targets)  # image -> smell
        loss_s = F.cross_entropy(logits.t(), targets)  # smell -> image
        return {
            "loss": 0.5 * (loss_i + loss_s),
            "loss_image_to_smell": loss_i.detach(),
            "loss_smell_to_image": loss_s.detach(),
        }


class AliasMethod:
    """O(1) sampling from a discrete distribution (Walker's alias method).

    Used by ``memory_bank_cmc`` to draw negative indices uniformly at constant
    cost per sample, independent of dataset size.
    """

    def __init__(self, probs: torch.Tensor) -> None:
        probs = probs / probs.sum()
        n = len(probs)
        self.prob = torch.zeros(n)
        self.alias = torch.zeros(n, dtype=torch.int64)

        smaller, larger = [], []
        scaled = probs * n
        for i, p in enumerate(scaled):
            self.prob[i] = p
            (smaller if p < 1.0 else larger).append(i)

        while smaller and larger:
            small, large = smaller.pop(), larger.pop()
            self.alias[small] = large
            self.prob[large] = self.prob[large] - (1.0 - self.prob[small])
            (smaller if self.prob[large] < 1.0 else larger).append(large)

        for idx in larger + smaller:
            self.prob[idx] = 1.0

    def to(self, device: torch.device) -> "AliasMethod":
        self.prob = self.prob.to(device)
        self.alias = self.alias.to(device)
        return self

    def draw(self, n: int) -> torch.Tensor:
        k = self.alias.size(0)
        idx = torch.randint(0, k, (n,), device=self.prob.device, dtype=torch.long)
        bern = torch.bernoulli(self.prob[idx])
        return (idx * bern + self.alias[idx] * (1 - bern)).long()


class MemoryBankCMC(nn.Module):
    """Cross-modal NCE against EMA memory banks.

    Keeps one bank per modality. For a batch it scores each embedding against
    the *other* modality's bank at the positive index plus ``k`` sampled
    negatives, then applies softmax cross-entropy with the positive at index 0.
    """

    def __init__(
        self,
        n_data: int,
        embed_dim: int = 128,
        k: int = 1024,
        temperature: float = 0.07,
        momentum: float = 0.5,
    ) -> None:
        super().__init__()
        self.n_data = n_data
        self.k = min(k, max(n_data - 1, 1))
        self.temperature = temperature
        self.momentum = momentum
        self.multinomial = AliasMethod(torch.ones(n_data))

        stdv = 1.0 / (embed_dim / 3) ** 0.5
        self.register_buffer("memory_image", torch.rand(n_data, embed_dim).mul_(2 * stdv).add_(-stdv))
        self.register_buffer("memory_smell", torch.rand(n_data, embed_dim).mul_(2 * stdv).add_(-stdv))

    def forward(
        self, image_emb: torch.Tensor, smell_emb: torch.Tensor, index: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        batch = image_emb.size(0)
        device = image_emb.device
        self.multinomial.to(device)

        idx = self.multinomial.draw(batch * (self.k + 1)).view(batch, self.k + 1)
        idx[:, 0] = index  # slot 0 is the positive

        # Score each modality against the other's bank.
        weight_image = self.memory_image[idx.view(-1)].view(batch, self.k + 1, -1)
        out_smell = torch.bmm(weight_image, smell_emb.unsqueeze(2)).squeeze(2) / self.temperature

        weight_smell = self.memory_smell[idx.view(-1)].view(batch, self.k + 1, -1)
        out_image = torch.bmm(weight_smell, image_emb.unsqueeze(2)).squeeze(2) / self.temperature

        targets = torch.zeros(batch, dtype=torch.long, device=device)
        loss_i = F.cross_entropy(out_image, targets)
        loss_s = F.cross_entropy(out_smell, targets)

        self._update(image_emb, smell_emb, index)
        return {
            "loss": loss_i + loss_s,  # summed, not averaged, over the two directions
            "loss_image_to_smell": loss_i.detach(),
            "loss_smell_to_image": loss_s.detach(),
        }

    @torch.no_grad()
    def _update(self, image_emb: torch.Tensor, smell_emb: torch.Tensor, index: torch.Tensor) -> None:
        for bank, emb in ((self.memory_image, image_emb), (self.memory_smell, smell_emb)):
            current = bank.index_select(0, index)
            current.mul_(self.momentum).add_(emb.detach(), alpha=1.0 - self.momentum)
            bank.index_copy_(0, index, F.normalize(current, p=2, dim=1))


def build_loss(name: str, n_data: int, embed_dim: int, temperature: float, k: int, momentum: float):
    if name == "infonce":
        return InfoNCE(temperature=temperature)
    if name == "memory_bank_cmc":
        return MemoryBankCMC(
            n_data=n_data, embed_dim=embed_dim, k=k, temperature=temperature, momentum=momentum
        )
    raise ValueError(f"unknown loss {name!r}; choose 'infonce' or 'memory_bank_cmc'")
