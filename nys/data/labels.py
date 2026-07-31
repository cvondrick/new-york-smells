"""Label sets for the three recognition tasks.

All three are derived from the visual stream by GPT-4o and shipped with the
dataset; the smell encoder never sees them during contrastive pretraining.

===========  =======  ====================================================
task         classes  source
===========  =======  ====================================================
``scene``    8        ``setting_labels.json``, one setting per session
``object``   49       ``object_labels/`` -- 146 fine labels mapped to clusters
``material`` 51       ``material_labels.json`` + frozen ``material_to_idx.txt``
===========  =======  ====================================================

The class counts are corroborated by the paper's chance rates: 12.5% = 1/8,
2.0% ~ 1/49, 1.9% ~ 1/54 (materials before empty classes are dropped).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .splits import split_global_id

#: Fixed ordering, frozen so that probe heads trained at different times remain
#: comparable and released checkpoints keep their class indices.
SCENE_TO_IDX: dict[str, int] = {
    "campus building": 0,
    "campus outdoors": 1,
    "apartment": 2,
    "street/park": 3,
    "dining hall": 4,
    "library": 5,
    "gym": 6,
    "office": 7,
}


@dataclass
class LabelSet:
    """Maps ``global_id`` -> class index, plus the class names."""

    task: str
    classes: list[str]
    by_global_id: dict[str, int]

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def get(self, global_id: str) -> int | None:
        return self.by_global_id.get(global_id)

    def chance(self) -> float:
        """Uniform-guess accuracy in percent, for sanity-checking the probes."""
        return 100.0 / self.n_classes


def _require(path: Path, what: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"{what} not found at {path}. It ships with the dataset release; "
            "re-run `python -m nys.data.download` if your copy predates it."
        )
    return path


def load_scene_labels(root: str | Path, global_ids: list[str]) -> LabelSet:
    root = Path(root)
    blob = json.loads(_require(root / "setting_labels.json", "scene labels").read_text())
    sessions = blob.get("sessions", blob)
    by_gid = {}
    for gid in global_ids:
        session = split_global_id(gid)[0]
        entry = sessions.get(session)
        if not entry:
            continue
        setting = entry["setting"] if isinstance(entry, dict) else entry
        idx = SCENE_TO_IDX.get(setting)
        if idx is not None:
            by_gid[gid] = idx
    classes = [name for name, _ in sorted(SCENE_TO_IDX.items(), key=lambda kv: kv[1])]
    return LabelSet("scene", classes, by_gid)


def load_object_labels(root: str | Path, global_ids: list[str]) -> LabelSet:
    root = Path(root)
    label_dir = root / "object_labels"
    labels = json.loads(_require(label_dir / "object_labels.json", "object labels").read_text())
    clusters = json.loads(_require(label_dir / "object_clusters.json", "object clusters").read_text())
    to_cluster = json.loads(
        _require(label_dir / "label_to_cluster.json", "label->cluster map").read_text()
    )
    # Class order comes from the cluster file, so indices are stable.
    classes = [c["name"] for c in clusters["clusters"]]
    cluster_to_idx = {name: i for i, name in enumerate(classes)}

    by_gid = {}
    for gid in global_ids:
        session, _, object_idx = split_global_id(gid)
        entry = labels.get(session, {}).get(str(object_idx))
        if not entry:
            continue
        cluster = to_cluster.get(entry["label"])
        if cluster in cluster_to_idx:
            by_gid[gid] = cluster_to_idx[cluster]
    return LabelSet("object", classes, by_gid)


def load_material_labels(root: str | Path, global_ids: list[str]) -> LabelSet:
    root = Path(root)
    labels = json.loads(_require(root / "material_labels.json", "material labels").read_text())
    idx_path = root / "material_to_idx.txt"
    if idx_path.exists():
        material_to_idx = json.loads(idx_path.read_text())
    else:
        # Fall back to the taxonomy order, dropping 'unlabeled' and any class
        # with no samples, which is the reduction that yields the 51 classes.
        taxonomy = json.loads(_require(root / "materials.json", "material taxonomy").read_text())
        present = {
            entry["label"]
            for session in labels.values()
            for entry in session.values()
            if entry.get("label") and entry["label"] != "unlabeled"
        }
        ordered = [m for m in taxonomy if m in present]
        material_to_idx = {name: i for i, name in enumerate(ordered)}

    classes = [name for name, _ in sorted(material_to_idx.items(), key=lambda kv: kv[1])]
    by_gid = {}
    for gid in global_ids:
        session, _, object_idx = split_global_id(gid)
        entry = labels.get(session, {}).get(str(object_idx))
        if not entry:
            continue
        idx = material_to_idx.get(entry.get("label"))
        if idx is not None:
            by_gid[gid] = idx
    return LabelSet("material", classes, by_gid)


LOADERS = {
    "scene": load_scene_labels,
    "object": load_object_labels,
    "material": load_material_labels,
}


def load_labels(root: str | Path, task: str, global_ids: list[str]) -> LabelSet:
    if task not in LOADERS:
        raise ValueError(f"unknown task {task!r}; choose from {sorted(LOADERS)}")
    return LOADERS[task](root, global_ids)
