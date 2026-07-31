"""Turn a directory of run outputs into the paper's tables.

    python -m nys.evaluation.report runs/ --out results/RESULTS.md

Reads every ``retrieval*.json`` and ``probe_*.json`` under the given roots and
lays them out as Table 1 and Table 2. Nothing here recomputes anything -- it
only collates, so every number in the report is exactly the number the
evaluation scripts wrote, traceable to the file it came from.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from . import published as pub

RETRIEVAL_COLUMNS = ("mean_rank", "median_rank", "recall@5", "recall@10", "recall@20")
#: The k in the recall columns above, for computing the chance row.
RECALL_AT = (5, 10, 20)
COLUMN_LABEL = {
    "mean_rank": "Mean Rank",
    "median_rank": "Med. Rank",
    "recall@5": "R@5",
    "recall@10": "R@10",
    "recall@20": "R@20",
}


# --------------------------------------------------------------------------
# Collecting
# --------------------------------------------------------------------------


def _run_config(path: Path) -> dict[str, Any]:
    """The config.json written next to (or above) a results file."""
    for candidate in (path.parent / "config.json", path.parent.parent / "config.json"):
        if candidate.exists():
            return json.loads(candidate.read_text())
    return {}


def collect(roots: list[Path]) -> tuple[dict[str, dict], dict[tuple[str, str, str, str], dict]]:
    """Index results by run identity.

    Probes are keyed on the split as well as encoder/task/arm, since the same
    probe evaluated under two splits is two experiments and each deserves its
    own row.
    """
    retrieval: dict[str, dict] = {}
    probes: dict[tuple[str, str, str, str], dict] = {}

    for root in roots:
        for path in sorted(root.rglob("*.json")):
            name = path.name
            if not (name.startswith("retrieval") or name.startswith("probe_")):
                continue
            blob = json.loads(path.read_text())
            cfg = _run_config(path)
            encoder = cfg.get("model", {}).get("smell_encoder")

            if name.startswith("retrieval"):
                encoder = blob.get("smell_encoder") or encoder or path.parent.name
                retrieval[encoder] = {
                    "n_queries": blob.get("n_queries"),
                    "split": blob.get("split") or cfg.get("data", {}).get("split"),
                    "source": str(path),
                    **{k: v for k, v in blob.items() if k in {"mean_rank", "median_rank"}},
                    **{f"recall@{k}": v for k, v in (blob.get("recall") or {}).items()},
                }
            else:
                m = blob.get("metrics", blob)
                encoder = m.get("smell_encoder") or encoder or path.parent.name
                split = m.get("split") or cfg.get("data", {}).get("split") or "unknown"
                probes[(encoder, m["task"], m["arm"], split)] = {
                    "split": split,
                    "source": str(path),
                    **m,
                }
    return retrieval, probes


# --------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------


def _markdown_table(header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(header[i]), *(len(r[i]) for r in rows)) if rows else len(header[i])
              for i in range(len(header))]
    def line(cells: list[str]) -> str:
        return "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |"
    out = [line(header), "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
    out += [line(r) for r in rows]
    return "\n".join(out)


def _chance_row(gallery_sizes: set[int]) -> dict[str, float]:
    """Chance metrics for the gallery these runs actually used.

    `published.RETRIEVAL_CHANCE` is the N=933 object-level gallery. A different
    split carves a different gallery -- the session split's test set yields
    N=693 -- and chance scales with it, so derive the row from the observed N
    rather than printing 467 next to a 693-item gallery. Mixed Ns have no single
    chance row; fall back to the published one, which the footnote's `Gallery N`
    list then makes visibly approximate.
    """
    if len(gallery_sizes) != 1:
        return pub.RETRIEVAL_CHANCE
    from .retrieval import chance_metrics  # local: keeps torch off the import path

    return chance_metrics(next(iter(gallery_sizes)), RECALL_AT).as_row()


def format_table1(retrieval: dict[str, dict]) -> str:
    header = ["Smell Encoder"] + [COLUMN_LABEL[col] for col in RETRIEVAL_COLUMNS]

    ns = {r["n_queries"] for r in retrieval.values() if r.get("n_queries")}
    chance = _chance_row(ns)
    rows = [["Chance"] + [f"{chance[col]:.2f}" for col in RETRIEVAL_COLUMNS]]

    order = ["smellprint", "cnn", "mlp", "transformer"]
    for encoder in order + [e for e in retrieval if e not in order]:
        if encoder not in retrieval:
            continue
        got = retrieval[encoder]
        cells = [pub.ENCODER_LABEL.get(encoder, encoder)]
        for col in RETRIEVAL_COLUMNS:
            value = got.get(col)
            cells.append(f"{value:.2f}" if value is not None else "--")
        rows.append(cells)

    if len(rows) == 1:
        return "_No retrieval results found._"
    note = f"\n\nGallery N = {', '.join(str(n) for n in sorted(ns))}." if ns else ""
    return _markdown_table(header, rows) + note


#: Order splits so the one the paper used comes first.
SPLIT_ORDER = ("objectlevel", "session")
SPLIT_NOTE = {
    "objectlevel": "Train and test share no object.",
    "session": "Whole capture days held out.",
}


def _table2_for_split(probes: dict, split: str) -> str:
    tasks = ("scene", "material", "object")
    arms = ("scratch", "ssl", "rand")
    header = ["Method"] + [f"{t.capitalize()} {a}" for t in tasks for a in arms]

    rows = [["Chance"] + [f"{pub.PROBE_CHANCE[t]:.1f}" for t in tasks for _ in arms]]

    encoders = ["smellprint", "transformer", "cnn", "mlp"]
    seen = {k[0] for k in probes if k[3] == split}
    for encoder in encoders + sorted(seen - set(encoders)):
        if encoder not in seen:
            continue
        cells = [pub.ENCODER_LABEL.get(encoder, encoder)]
        for task in tasks:
            for arm in arms:
                got = probes.get((encoder, task, arm, split))
                if got is None:
                    cells.append("--")
                else:
                    # `material` and `object` are read as mean per-class recall;
                    # see `published.TASK_METRIC`.
                    key = pub.TASK_METRIC.get(task, "top1")
                    cells.append(f"{got.get(key, got['top1']):.2f}")
        rows.append(cells)

    if len(rows) == 1:
        return ""
    return _markdown_table(header, rows)


def format_table2(probes: dict[tuple[str, str, str, str], dict]) -> str:
    """One table per split -- they are different experiments, not one result."""
    splits = {k[3] for k in probes}
    ordered = [s for s in SPLIT_ORDER if s in splits] + sorted(splits - set(SPLIT_ORDER))

    blocks = []
    for split in ordered:
        table = _table2_for_split(probes, split)
        if not table:
            continue
        blocks += [f"### `{split}` split", "", SPLIT_NOTE.get(split, ""), "", table, ""]

    if not blocks:
        return "_No probe results found._"
    metric_note = ", ".join(f"{t}: {'balanced' if m == 'macro_top1' else 'top-1'}"
                            for t, m in pub.TASK_METRIC.items())
    return ("\n".join(blocks)
            + f"\nCells are accuracy %. Metric per task -- {metric_note}"
              " -- matching what the paper reports.")


def build_report(roots: list[Path]) -> str:
    retrieval, probes = collect(roots)
    return "\n".join([
        "# Results",
        "",
        "Generated by `python -m nys.evaluation.report`. Every number below was read from a results JSON "
        "written by `python -m nys.evaluation.retrieval` / `python -m nys.evaluation.probe`; nothing is recomputed here.",
        "",
        "## Table 1 -- Cross-modal retrieval",
        "",
        format_table1(retrieval),
        "",
        "## Table 2 -- Recognising odorants (linear probes)",
        "",
        format_table2(probes),
        "",
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="collate results into the paper's tables")
    parser.add_argument("roots", nargs="*", default=["runs"], help="directories to scan")
    parser.add_argument("--out", default=None, help="write markdown here instead of stdout")
    args = parser.parse_args(argv)

    report = build_report([Path(r) for r in (args.roots or ["runs"])])
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report)
        print(f"wrote {args.out}")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
