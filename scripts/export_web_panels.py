"""Export the data the project page's interactive panels run on.

Three panels, one pass over the checkpoints:

``retrieval.json``
    The 933-image gallery, plus image and smell embeddings for all four smell
    encoders. The page computes cosine similarity itself, so switching encoders
    and re-ranking is a real computation in the browser rather than a lookup
    into a baked table.

``recognition.json``
    Per-sample linear-probe distributions over scene / material / object, for
    every gallery sample. Probes are trained here exactly as
    ``nys.evaluation.probe`` trains them -- same arm, optimizer, schedule and
    epoch count -- so the accuracies printed alongside are the paper's.

``smellspace.json``
    A 2-D UMAP of the gallery's olfaction embeddings in two spaces: the raw
    hand-crafted smellprint, and the learned COIP embedding. Toggling between
    them is Table 1's "raw beats smellprint" result, as a picture.

Embeddings ship as int8. That is a lossy choice made deliberately: float16
would be 1.9 MB for the four encoders. The quantisation error is measured and
reported at the end of the run, and every aggregate the page displays is
recomputed here *from the quantised vectors*, so the panel's arithmetic and its
headline numbers agree with each other. If quantisation moved a metric, the
number on the page would move with it -- it does not.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from nys.config import Config, config_from_args, add_config_args
from nys.data.dataset import SmellDataset
from nys.data.labels import load_labels
from nys.evaluation.retrieval import carve_gallery, retrieval_metrics
from nys.models import COIP, LinearProbe, load_checkpoint
from nys.utils import adjust_learning_rate, macro_accuracy, seed_everything, setup_logging

ENCODERS = ["transformer", "cnn", "mlp", "smellprint"]
TASKS = ["scene", "material", "object"]
#: How many retrieved images the panel can show for one query.
TOPK = 24

log = logging.getLogger("nys")


# -- packing -------------------------------------------------------------
#
# int8 with a *per-row* scale. A single global scale wastes most of the range:
# these vectors are L2-normalised over 128 dims, so a typical component is
# ~0.09 while the largest in the matrix is several times that, and every row
# pays for the outlier. Per-row scaling costs 933 floats per matrix -- 3.7 KB
# against 119 KB of payload -- and takes rank fidelity from 54-72% exact to
# very nearly all of it.


def quantise(x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    arr = x.detach().cpu().numpy().astype(np.float32)
    scales = np.abs(arr).max(axis=1)
    scales = np.maximum(scales, 1e-8).astype(np.float32)
    q = np.clip(np.rint(arr / scales[:, None] * 127.0), -127, 127).astype(np.int8)
    return q, scales


def dequantise(q: np.ndarray, scales: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(q.astype(np.float32) * (scales[:, None] / 127.0))


# -- stage 1: embeddings and ranks ---------------------------------------


def build_gallery(cfg: Config) -> tuple[SmellDataset, Subset]:
    dataset = SmellDataset(
        root=cfg.data.root,
        split=cfg.data.split,
        mode="test",
        raw_length=cfg.data.raw_length,
        image_size=cfg.data.image_size,
        resize_size=cfg.data.resize_size,
        seed=cfg.train.seed,
    )
    gallery, _val = carve_gallery(dataset, cfg.eval.val_fraction, cfg.eval.split_seed)
    return dataset, gallery


@torch.no_grad()
def encode_gallery(cfg: Config, gallery: Subset, encoder: str, ckpt: Path, device):
    """Image and smell embeddings for one encoder, in gallery order."""
    model = COIP(
        smell_encoder=encoder,
        embed_dim=cfg.model.embed_dim,
        pretrained=cfg.model.pretrained,
        seq_len=gallery.dataset.seq_len,
        n_sensors=cfg.model.n_sensors,
    ).to(device)
    report = load_checkpoint(model, ckpt)
    if report["missing"]:
        log.warning("%s: %d params not in checkpoint", encoder, len(report["missing"]))
    model.eval()

    smell_input = "smellprint" if encoder == "smellprint" else "raw"
    loader = DataLoader(gallery, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    images, smells = [], []
    for batch in loader:
        image_emb, smell_emb = model(
            batch["image"].to(device, non_blocking=True),
            batch[smell_input].to(device, non_blocking=True),
        )
        images.append(image_emb.float().cpu())
        smells.append(smell_emb.float().cpu())
    del model
    torch.cuda.empty_cache()
    return torch.cat(images), torch.cat(smells)


def ranks_of(image_emb: torch.Tensor, smell_emb: torch.Tensor) -> torch.Tensor:
    """1-based rank of the true image for each smell query. Mirrors
    ``retrieval.retrieval_metrics`` exactly."""
    sim = smell_emb @ image_emb.t()
    positive = sim.diagonal().unsqueeze(1)
    return (sim > positive).sum(dim=1) + 1


# -- stage 2: probes ------------------------------------------------------


@torch.no_grad()
def cache_features(model: COIP, dataset, smell_input: str, device, penultimate: bool):
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    feats, labels = [], []
    for batch in loader:
        feats.append(
            model.encode_smell(
                batch[smell_input].to(device, non_blocking=True), return_penultimate=penultimate
            ).float().cpu()
        )
        labels.append(batch["label"])
    return torch.cat(feats), torch.cat(labels)


def train_probe(cfg: Config, task: str, encoder: str, ckpt: Path, device):
    """One frozen-encoder ('ssl') linear probe, trained as nys.evaluation.probe
    trains it. Returns (test softmax, test labels, test global ids, classes,
    top1, macro)."""
    common = dict(
        root=cfg.data.root, split=cfg.data.split, raw_length=cfg.data.raw_length,
        task=task, image_size=cfg.data.image_size, resize_size=cfg.data.resize_size,
        seed=cfg.train.seed, load_image=False,
    )
    train_set = SmellDataset(mode="train", balance_categories=True, **common)
    test_set = SmellDataset(mode="test", norm_stats=train_set.stats, **common)
    n_classes = train_set.labels.n_classes

    model = COIP(
        smell_encoder=encoder, embed_dim=cfg.model.embed_dim, pretrained=cfg.model.pretrained,
        seq_len=train_set.seq_len, n_sensors=cfg.model.n_sensors,
    ).to(device)
    load_checkpoint(model, ckpt)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    smell_input = "smellprint" if encoder == "smellprint" else "raw"
    xtr, ytr = cache_features(model, train_set, smell_input, device, cfg.probe.penultimate)
    xte, yte = cache_features(model, test_set, smell_input, device, cfg.probe.penultimate)

    probe = LinearProbe(xtr.shape[1], n_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        probe.parameters(), lr=cfg.probe.lr, momentum=cfg.probe.momentum,
        weight_decay=cfg.probe.weight_decay,
    )
    train_loader = DataLoader(TensorDataset(xtr, ytr), batch_size=cfg.probe.batch_size, shuffle=True)

    for epoch in range(1, cfg.probe.epochs + 1):
        adjust_learning_rate(
            optimizer, epoch, cfg.probe.lr, cfg.probe.lr_decay_epochs, cfg.probe.lr_decay_rate
        )
        probe.train()
        for features, target in train_loader:
            loss = criterion(probe(features.to(device)), target.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    probe.eval()
    with torch.no_grad():
        logits = probe(xte.to(device)).cpu()
    prob = logits.softmax(1)
    pred = logits.argmax(1)
    top1 = float((pred == yte).float().mean() * 100)
    macro = float(macro_accuracy(pred, yte, n_classes))
    log.info("probe %-8s top1 %5.2f%%  macro %5.2f%%  chance %.2f%%",
             task, top1, macro, 100.0 / n_classes)
    return prob, yte, list(test_set.ids), train_set.labels.classes, top1, macro


# -- stage 3: projection --------------------------------------------------


def project(x: np.ndarray, seed: int) -> np.ndarray:
    """2-D UMAP, cosine metric, rescaled into the unit square."""
    import umap

    reducer = umap.UMAP(
        n_components=2, n_neighbors=25, min_dist=0.12, metric="cosine", random_state=seed
    )
    xy = reducer.fit_transform(x).astype(np.float32)
    lo, hi = xy.min(0), xy.max(0)
    span = np.maximum(hi - lo, 1e-6)
    return (xy - lo) / span


# -- main -----------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    parser.add_argument("--checkpoints", default="dist/checkpoints",
                        help="directory holding <encoder>/model.pth")
    parser.add_argument("--out", required=True, help="output directory for the JSON files")
    parser.add_argument("--browse", required=True,
                        help="browse data root, for thumbnails and labels")
    parser.add_argument("--skip-probes", action="store_true")
    parser.add_argument("--skip-umap", action="store_true")
    args = parser.parse_args(argv)

    setup_logging()
    cfg = config_from_args(args)
    seed_everything(cfg.train.seed, cfg.train.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_root = Path(args.checkpoints)

    dataset, gallery = build_gallery(cfg)
    gids = [dataset.sample_ids[i] for i in gallery.indices]
    log.info("gallery N=%d", len(gids))

    # Human-readable labels for every gallery member, from the browse export
    # the mosaic already uses -- same strings, so the panels agree with it.
    browse = {s["id"].replace("/", "_"): s
              for s in json.loads((Path(args.browse) / "samples.json").read_text())}
    scene_labels = load_labels(cfg.data.root, "scene", gids)

    from nys.data.splits import split_global_id

    items = []
    for gid in gids:
        session, idx, _ = split_global_id(gid)
        meta = browse.get(f"{session}_{idx}", {})
        scene_idx = scene_labels.get(gid)
        items.append({
            "id": gid,
            "session": session,
            "idx": int(idx),
            "object": meta.get("object", ""),
            "material": meta.get("material", ""),
            "location": meta.get("location", ""),
            "scene": scene_labels.classes[scene_idx] if scene_idx is not None else "",
            "smellprint": [round(v, 4) for v in meta.get("smellprint", [])],
        })

    # -- retrieval -------------------------------------------------------
    retrieval = {"n": len(gids), "dim": cfg.model.embed_dim, "topk": TOPK,
                 "items": items, "encoders": {}}
    qerr = {}
    embeddings = {}
    for encoder in ENCODERS:
        ckpt = ckpt_root / encoder / "model.pth"
        if not ckpt.exists():
            log.warning("no checkpoint for %s, skipping", encoder)
            continue
        image_emb, smell_emb = encode_gallery(cfg, gallery, encoder, ckpt, device)
        exact = retrieval_metrics(image_emb, smell_emb, cfg.eval.recall_at)

        qi_i8, qi_s = quantise(image_emb)
        qs_i8, qs_s = quantise(smell_emb)
        # Recompute the headline numbers from what the browser will actually
        # hold, so the panel's own arithmetic reproduces them.
        qi, qs = dequantise(qi_i8, qi_s), dequantise(qs_i8, qs_s)
        quant = retrieval_metrics(qi, qs, cfg.eval.recall_at)
        r_exact, r_quant = ranks_of(image_emb, smell_emb), ranks_of(qi, qs)
        qerr[encoder] = {
            "rank_identical_pct": round(float((r_exact == r_quant).float().mean() * 100), 2),
            "max_rank_shift": int((r_exact - r_quant).abs().max()),
            "mean_rank_exact": round(exact.mean_rank, 2),
            "mean_rank_quantised": round(quant.mean_rank, 2),
        }
        log.info("%-11s mean %.1f med %.0f  R@5 %.2f R@10 %.2f R@20 %.2f | int8 ranks %.1f%% exact",
                 encoder, quant.mean_rank, quant.median_rank, quant.recall[5],
                 quant.recall[10], quant.recall[20], qerr[encoder]["rank_identical_pct"])

        # Binary sidecar: [image int8][smell int8][image scales f32][smell scales f32].
        # Out of the JSON so the page parses metadata instantly and fetches the
        # 239 KB of vectors per encoder only when that chip is pressed.
        blob = qi_i8.tobytes() + qs_i8.tobytes() + qi_s.tobytes() + qs_s.tobytes()
        (out / f"emb-{encoder}.bin").write_bytes(blob)

        retrieval["encoders"][encoder] = {
            "bin": f"emb-{encoder}.bin",
            "mean_rank": round(quant.mean_rank, 1),
            "median_rank": quant.median_rank,
            "recall": {str(k): round(v, 2) for k, v in sorted(quant.recall.items())},
            "ranks": [int(v) for v in r_quant],
        }
        embeddings[encoder] = qs

    retrieval["chance"] = {
        "mean_rank": (len(gids) + 1) / 2,
        "median_rank": (len(gids) + 1) // 2,
        "recall": {str(k): round(100.0 * k / len(gids), 2) for k in cfg.eval.recall_at},
    }
    retrieval["quantisation"] = qerr
    (out / "retrieval.json").write_text(json.dumps(retrieval, separators=(",", ":")))
    log.info("wrote retrieval.json (%.0f KB)", (out / "retrieval.json").stat().st_size / 1024)

    # -- recognition -----------------------------------------------------
    if not args.skip_probes:
        ckpt = ckpt_root / "transformer" / "model.pth"
        recognition = {"encoder": "transformer", "arm": "ssl", "tasks": {}, "ids": gids}
        want = {g: i for i, g in enumerate(gids)}
        for task in TASKS:
            prob, labels, test_ids, classes, top1, macro = train_probe(
                cfg, task, "transformer", ckpt, device
            )
            # Keep only gallery members, in gallery order; -1 marks a sample the
            # task has no label for (materials and objects are not exhaustive).
            top = [None] * len(gids)
            truth = [-1] * len(gids)
            for row, gid in enumerate(test_ids):
                slot = want.get(gid)
                if slot is None:
                    continue
                p = prob[row]
                order = torch.argsort(p, descending=True)[:5]
                top[slot] = [[int(c), round(float(p[c]), 4)] for c in order]
                truth[slot] = int(labels[row])
            recognition["tasks"][task] = {
                "classes": classes, "chance": round(100.0 / len(classes), 2),
                "top1": round(top1, 2), "macro_top1": round(macro, 2),
                "top5": top, "truth": truth,
            }
        (out / "recognition.json").write_text(json.dumps(recognition, separators=(",", ":")))
        log.info("wrote recognition.json (%.0f KB)",
                 (out / "recognition.json").stat().st_size / 1024)

    # -- smell space -----------------------------------------------------
    if not args.skip_umap:
        coip = embeddings["transformer"].numpy()
        raw_sp = np.array([it["smellprint"] for it in items], dtype=np.float32)
        space = {
            "n": len(gids),
            "coip": project(coip, cfg.train.seed).round(4).tolist(),
            "smellprint": project(raw_sp, cfg.train.seed).round(4).tolist(),
        }
        (out / "smellspace.json").write_text(json.dumps(space, separators=(",", ":")))
        log.info("wrote smellspace.json (%.0f KB)",
                 (out / "smellspace.json").stat().st_size / 1024)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
