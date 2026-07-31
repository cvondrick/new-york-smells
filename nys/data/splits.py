"""Train/test splits.

The released ``splits.json`` carries the splits used in the paper. Sample
identity is the ``global_id`` from ``sample_metadata``, formatted
``{session}_{sample_idx}_{object_idx}``.

Splits:

``objectlevel``
    85/15 over *objects*, so an object's two samples never straddle the
    boundary. This is the paper's split and the default here.
``session``
    Whole sessions held out, grouped by capture day.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Split:
    name: str
    train_ids: list[str]
    test_ids: list[str]

    @property
    def n_train(self) -> int:
        return len(self.train_ids)

    @property
    def n_test(self) -> int:
        return len(self.test_ids)

    def object_leakage(self) -> int:
        """Objects with samples on both sides. 0 for ``objectlevel``."""
        return len(_object_keys(self.train_ids) & _object_keys(self.test_ids))


def _object_keys(global_ids: list[str]) -> set[str]:
    out = set()
    for gid in global_ids:
        session, _, object_idx = split_global_id(gid)
        out.add(f"{session}_{object_idx}")
    return out


def split_global_id(global_id: str) -> tuple[str, int, int]:
    """``2025-04-28_17-30-00_5_2`` -> ``('2025-04-28_17-30-00', 5, 2)``.

    The session id itself contains underscores, so split from the right.
    """
    session, sample_idx, object_idx = global_id.rsplit("_", 2)
    return session, int(sample_idx), int(object_idx)


def load_split(root: str | Path, name: str = "objectlevel") -> Split:
    path = Path(root) / "splits.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m nys.data.download` first, or point data.root at the "
            "directory containing the session folders."
        )
    blob = json.loads(path.read_text())
    if name not in blob:
        raise KeyError(f"split {name!r} not in {path}; available: {sorted(blob)}")
    entry = blob[name]

    if name == "session":
        # Stored as a session -> split mapping rather than id lists; expand it
        # against whatever sessions are actually present on disk.
        train_sessions = set(entry["train_sessions"])
        test_sessions = set(entry["test_sessions"])
        train_ids, test_ids = [], []
        for gid in _all_global_ids(root):
            session = split_global_id(gid)[0]
            if session in train_sessions:
                train_ids.append(gid)
            elif session in test_sessions:
                test_ids.append(gid)
        return Split(name, sorted(train_ids), sorted(test_ids))

    return Split(name, list(entry["train"]), list(entry["test"]))


def _all_global_ids(root: str | Path) -> list[str]:
    """Every ``global_id`` present under ``root``, read from sample metadata."""
    root = Path(root)
    out = []
    for session_dir in sorted(root.glob("[0-9][0-9][0-9][0-9]-*")):
        meta_dir = session_dir / "sample_metadata"
        if not meta_dir.is_dir():
            continue
        for meta_path in meta_dir.glob("sample_*.json"):
            gid = json.loads(meta_path.read_text()).get("global_id")
            if gid:
                out.append(gid)
    return out
