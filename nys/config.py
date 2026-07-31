"""Configuration.

A run is fully described by a `Config`. Load one from YAML, override any field
from the command line with dotted keys::

    python -m nys.train --config configs/coip_transformer.yaml --train.lr 1e-4 --data.split session

Nothing in this repo reads a hardcoded path; everything a run touches comes
from here.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SMELL_ENCODERS = ("transformer", "mlp", "cnn", "smellprint")
SPLITS = ("objectlevel", "session", "uniform")
LOSSES = ("infonce", "memory_bank_cmc")
TASKS = ("scene", "object", "material")
PROBE_ARMS = ("rand", "ssl", "scratch")


@dataclass
class DataConfig:
    #: Root of the extracted dataset (the dir holding the ``2025-*`` session dirs).
    root: str = "data/new-york-smells"
    #: Which split from ``splits.json`` to use.
    split: str = "objectlevel"
    #: Timesteps kept from each of the baseline and sample stages. 14 is the
    #: global minimum across all released sessions; shorter runs are padded.
    raw_length: int = 14
    image_size: int = 224
    resize_size: int = 256
    num_workers: int = 8
    #: 'auto' prefers the parquet configs and falls back to the per-session
    #: tree; 'parquet' or 'files' pin one layout. See nys/data/parquet.py.
    source: str = "auto"
    #: Oversample minority classes up to the majority count. Train split only,
    #: and only for the probing tasks.
    balance_categories: bool = False

    def __post_init__(self) -> None:
        if self.split not in SPLITS:
            raise ValueError(f"data.split must be one of {SPLITS}, got {self.split!r}")
        if self.raw_length < 1:
            raise ValueError(f"data.raw_length must be >= 1, got {self.raw_length}")


@dataclass
class ModelConfig:
    #: Which olfaction encoder. See ``nys/models/smell.py`` for the registry.
    smell_encoder: str = "transformer"
    image_backbone: str = "resnet50"
    #: Joint embedding dim. The released checkpoints use 128.
    embed_dim: int = 128
    #: ImageNet initialisation for the image tower.
    pretrained: bool = True
    #: Freeze the image tower (and pin its BatchNorm to eval). Off for
    #: contrastive pretraining; used by the 'scratch' probing arm.
    vision_frozen: bool = False
    #: Number of sensor channels on the Cyranose 320.
    n_sensors: int = 32

    def __post_init__(self) -> None:
        if self.smell_encoder not in SMELL_ENCODERS:
            raise ValueError(
                f"model.smell_encoder must be one of {SMELL_ENCODERS}, got {self.smell_encoder!r}"
            )

    @property
    def smell_input(self) -> str:
        """``smellprint`` encoders take the (32,) feature; the rest take (2T, 32) raw."""
        return "smellprint" if self.smell_encoder == "smellprint" else "raw"


@dataclass
class TrainConfig:
    loss: str = "infonce"
    temperature: float = 0.07
    #: memory_bank_cmc only: number of sampled negatives, and the EMA rate.
    nce_k: int = 1024
    nce_m: float = 0.5
    batch_size: int = 128
    epochs: int = 240
    lr: float = 1e-4
    lr_decay_epochs: tuple[int, ...] = (120, 160)
    lr_decay_rate: float = 0.1
    #: Applied by both optimizers. The released checkpoints were trained at 0.
    weight_decay: float = 0.0
    optimizer: str = "adam"
    momentum: float = 0.9
    save_freq: int = 10
    print_freq: int = 20
    seed: int = 0
    #: cudnn.deterministic. Costs throughput, buys reproducibility.
    deterministic: bool = True

    def __post_init__(self) -> None:
        if self.loss not in LOSSES:
            raise ValueError(f"train.loss must be one of {LOSSES}, got {self.loss!r}")
        self.lr_decay_epochs = tuple(self.lr_decay_epochs)


@dataclass
class ProbeConfig:
    task: str = "scene"
    arm: str = "ssl"
    epochs: int = 60
    batch_size: int = 256
    lr: float = 1.0
    optimizer: str = "sgd"
    momentum: float = 0.9
    weight_decay: float = 0.0
    lr_decay_epochs: tuple[int, ...] = (30, 40, 50)
    lr_decay_rate: float = 0.2
    #: The 'scratch' arm trains the encoder as well as the head. `lr` above is
    #: the rate for a single linear layer on a frozen representation, which is
    #: far too large for encoder weights, so encoder parameters get their own
    #: rate and optimizer -- by default the contrastive run's settings.
    scratch_lr: float = 1.0e-4
    scratch_optimizer: str = "adam"
    #: Probe the pre-projection feature instead of the 128-d output.
    penultimate: bool = False

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"probe.task must be one of {TASKS}, got {self.task!r}")
        if self.arm not in PROBE_ARMS:
            raise ValueError(f"probe.arm must be one of {PROBE_ARMS}, got {self.arm!r}")
        self.lr_decay_epochs = tuple(self.lr_decay_epochs)


@dataclass
class EvalConfig:
    #: Fraction of the test split held out as validation, so that model
    #: selection does not touch the reported gallery.
    val_fraction: float = 0.1
    #: Seed for that carve-out. 42 reproduces the published N=933 gallery.
    split_seed: int = 42
    #: Gallery size. None means "rank against the whole gallery", as in the paper.
    gallery_size: int | None = None
    recall_at: tuple[int, ...] = (5, 10, 20)

    def __post_init__(self) -> None:
        self.recall_at = tuple(self.recall_at)


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    output_dir: str = "runs/default"
    #: Checkpoint to load. None trains from scratch / probes random weights.
    checkpoint: str | None = None

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Config":
        sections = {
            "data": DataConfig,
            "model": ModelConfig,
            "train": TrainConfig,
            "probe": ProbeConfig,
            "eval": EvalConfig,
        }
        kwargs: dict[str, Any] = {}
        for key, value in raw.items():
            if key in sections:
                if not isinstance(value, dict):
                    raise TypeError(f"config section {key!r} must be a mapping")
                unknown = set(value) - {f.name for f in dataclasses.fields(sections[key])}
                if unknown:
                    raise ValueError(f"unknown keys in {key!r}: {sorted(unknown)}")
                kwargs[key] = sections[key](**value)
            elif key in {f.name for f in dataclasses.fields(cls)}:
                kwargs[key] = value
            else:
                raise ValueError(f"unknown config key {key!r}")
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls.from_dict(raw)


def _coerce(current: Any, text: str) -> Any:
    """Coerce a CLI string to the type of the value it replaces."""
    if current is None:
        return text
    if isinstance(current, bool):
        low = text.lower()
        if low in {"true", "1", "yes"}:
            return True
        if low in {"false", "0", "no"}:
            return False
        raise ValueError(f"cannot parse {text!r} as bool")
    if isinstance(current, tuple):
        inner = type(current[0]) if current else int
        return tuple(inner(p) for p in text.replace(",", " ").split())
    return type(current)(text)


def apply_overrides(cfg: Config, overrides: list[str]) -> Config:
    """Apply ``section.field=value`` or ``--section.field value`` overrides in place."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        dotted, _, text = item.partition("=")
        dotted = dotted.lstrip("-")
        target: Any = cfg
        parts = dotted.split(".")
        for part in parts[:-1]:
            if not hasattr(target, part):
                raise ValueError(f"unknown config section {part!r} in {dotted!r}")
            target = getattr(target, part)
        leaf = parts[-1]
        if not hasattr(target, leaf):
            raise ValueError(f"unknown config field {dotted!r}")
        setattr(target, leaf, _coerce(getattr(target, leaf), text))
        if hasattr(target, "__post_init__"):
            target.__post_init__()
    return cfg


def add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=str, default=None, help="path to a YAML config")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config field, e.g. --set train.lr=1e-4 (repeatable)",
    )


def config_from_args(args: argparse.Namespace) -> Config:
    cfg = Config.from_yaml(args.config) if args.config else Config()
    return apply_overrides(cfg, args.overrides)
