"""Load released COIP checkpoints from the Hub.

    from nys.models import from_pretrained
    model = from_pretrained("transformer")

Weights are downloaded once and cached by ``huggingface_hub``. Pass a local
path to load a file you trained yourself.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .coip import COIP, load_checkpoint

REPO_ID = "cvlab/new-york-smells-coip"

#: Which encoders are released.
AVAILABLE = ("transformer", "cnn", "mlp", "smellprint")
DEFAULT_SEQ_LEN = 28


def checkpoint_path(encoder: str, revision: str | None = None) -> Path:
    """Fetch a checkpoint from the Hub, returning its local path."""
    from huggingface_hub import hf_hub_download

    if encoder not in AVAILABLE:
        raise ValueError(f"unknown encoder {encoder!r}; released: {AVAILABLE}")
    return Path(hf_hub_download(
        repo_id=REPO_ID, filename=f"{encoder}/model.pth", revision=revision
    ))


def from_pretrained(
    encoder: str = "transformer",
    path: str | Path | None = None,
    device: str | torch.device = "cpu",
    revision: str | None = None,
) -> COIP:
    """Build a COIP model and load released (or local) weights into it."""
    source = Path(path) if path is not None else checkpoint_path(encoder, revision)

    blob = torch.load(source, map_location="cpu", weights_only=False)
    name = blob.get("smell_encoder", encoder) if isinstance(blob, dict) else encoder
    seq_len = blob.get("seq_len", DEFAULT_SEQ_LEN) if isinstance(blob, dict) else DEFAULT_SEQ_LEN
    embed_dim = blob.get("embed_dim", 128) if isinstance(blob, dict) else 128

    model = COIP(smell_encoder=name, embed_dim=embed_dim, pretrained=False, seq_len=seq_len)
    report = load_checkpoint(model, source)
    if report["missing"]:
        raise RuntimeError(
            f"{source}: {len(report['missing'])} parameters absent from the checkpoint "
            f"(first few: {report['missing'][:5]}). Refusing to return a half-initialised model."
        )
    return model.to(device).eval()
