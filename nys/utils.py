"""Shared helpers: seeding, meters, accuracy metrics, checkpoint key remapping."""

from __future__ import annotations

import logging
import os
import random
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import torch

LOGGER_NAME = "nys"


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed python, numpy and torch.

    Every source of randomness a run touches -- class balancing, dataloader
    shuffling, gallery carve-out, weight init -- derives from this seed, so a
    run is repeatable from its config alone.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int) -> None:
    """Give each dataloader worker a distinct, run-reproducible seed."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


@torch.no_grad()
def topk_accuracy(output: torch.Tensor, target: torch.Tensor, topk: Iterable[int] = (1,)) -> list[float]:
    """Top-k accuracy in percent."""
    topk = tuple(topk)
    maxk = min(max(topk), output.shape[1])
    batch_size = target.size(0)
    _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
    correct = pred.eq(target.view(-1, 1).expand_as(pred))
    out = []
    for k in topk:
        k = min(k, maxk)
        out.append(correct[:, :k].any(dim=1).float().sum().item() * 100.0 / batch_size)
    return out


@torch.no_grad()
def macro_accuracy(pred: torch.Tensor, target: torch.Tensor, n_classes: int) -> float:
    """Mean per-class recall, in percent -- 'balanced accuracy'.

    Plain top-1 rewards matching the test set's class prior, so on a skewed task
    it partly measures that prior: the largest material class alone is 13.7% of
    the test set. Averaging recall over classes puts every class on equal
    footing, which is the right lens for `material` and `object`.

    Equivalent to top-1 on a test set resampled to equal class counts, but
    computed exactly rather than by drawing duplicates. Classes absent from
    `target` are skipped -- they have no recall to average.
    """
    accs = []
    for c in range(n_classes):
        mask = target == c
        n = int(mask.sum())
        if n:
            accs.append(float((pred[mask] == c).sum()) / n)
    return 100.0 * sum(accs) / len(accs) if accs else 0.0


def adjust_learning_rate(
    optimizer: torch.optim.Optimizer,
    epoch: int,
    base_lr: float,
    decay_epochs: Iterable[int],
    decay_rate: float,
) -> float:
    """Step decay by ``decay_rate`` at each epoch in ``decay_epochs``.

    Each param group decays from *its own* starting rate, so an optimizer with
    separate encoder and head groups keeps their ratio. ``base_lr`` is only the
    value reported back for logging.
    """
    steps = sum(1 for e in decay_epochs if epoch >= e)
    scale = decay_rate**steps
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
        group["lr"] = group["initial_lr"] * scale
    return base_lr * scale


def strip_module_prefix(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Drop ``.module.`` inserted by ``nn.DataParallel``.

    A model saved while wrapped in DataParallel has keys like
    ``encoder.module.layer1...``. This repo stores unwrapped weights, so the
    prefix comes off on load.
    """
    out = {}
    for key, value in state_dict.items():
        parts = [p for p in key.split(".") if p != "module"]
        out[".".join(parts)] = value
    return out


def describe_state_dict_mismatch(
    model: torch.nn.Module, state_dict: Mapping[str, Any]
) -> tuple[list[str], list[str]]:
    """Return (missing, unexpected) keys without mutating the model."""
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state_dict.keys())
    return sorted(model_keys - ckpt_keys), sorted(ckpt_keys - model_keys)


def count_parameters(module: torch.nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)
