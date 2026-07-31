"""Reference constants for the results tables.

Chance rates and display names, kept in one place so that `report.py` renders
tables that read like the paper's without embedding presentation details in the
collation logic.

Metric, per task
----------------
`scene` is reported as plain top-1; `material` and `object` as balanced accuracy
(mean per-class recall). `scene` has 8 roughly even classes, so the two metrics
nearly coincide there. `material` (51 classes) and `object` (49) are heavily
skewed -- the largest material class alone is 13.7% of the test set -- so
weighting every class equally is what makes the number a statement about the
representation rather than about the class prior.
"""

from __future__ import annotations

#: Retrieval chance for the N=933 gallery: mean rank (N+1)/2, recall@k = 100k/N.
RETRIEVAL_CHANCE: dict[str, float] = {
    "mean_rank": 467.0,
    "median_rank": 467.0,
    "recall@5": 0.536,
    "recall@10": 1.07,
    "recall@20": 2.14,
}

#: Probing chance, 100/n_classes: scene 1/8, material 1/51, object 1/49.
PROBE_CHANCE: dict[str, float] = {
    "scene": 12.5,
    "material": 1.9,
    "object": 2.0,
}

#: Display names, so the report reads like the paper's tables.
ENCODER_LABEL = {
    "transformer": "Transformer (raw)",
    "cnn": "CNN (raw)",
    "mlp": "MLP (raw)",
    "smellprint": "MLP (smellprint)",
    "chance": "Chance",
}

#: The metric reported for each task. See the module docstring.
TASK_METRIC = {"scene": "top1", "material": "macro_top1", "object": "macro_top1"}
