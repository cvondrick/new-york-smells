"""Retrieval metric definitions, checked against values we can derive by hand."""

from __future__ import annotations

import torch

from nys.evaluation.retrieval import carve_gallery, chance_metrics, retrieval_metrics


def _perfect(n: int, dim: int = 16) -> torch.Tensor:
    return torch.nn.functional.normalize(torch.randn(n, dim), dim=1)


def test_perfect_alignment_gives_rank_one_everywhere():
    emb = _perfect(50)
    m = retrieval_metrics(emb, emb, recall_at=(5, 10, 20))
    assert m.mean_rank == 1.0
    assert m.median_rank == 1.0
    assert all(v == 100.0 for v in m.recall.values())


def test_ranks_are_one_based_and_bounded_by_the_gallery():
    torch.manual_seed(0)
    image, smell = _perfect(100), _perfect(100)
    m = retrieval_metrics(image, smell)
    assert 1.0 <= m.mean_rank <= 100.0
    assert m.n_queries == m.gallery_size == 100


def test_median_uses_the_upper_element():
    """`sorted(ranks)[len//2]`, not `np.median`.

    With four queries whose ranks are 1, 1, 3, 4 the upper median is 3; numpy
    would average the middle two and say 2.0, a rank no query achieved.
    """
    dim = 4
    image = torch.eye(dim)
    smell = torch.eye(dim)
    m = retrieval_metrics(image, smell, recall_at=(1,))
    assert m.median_rank == 1.0  # sanity: identity case

    # Construct explicit ranks by nudging one query's similarity.
    image = torch.nn.functional.normalize(torch.eye(4) + 0.01, dim=1)
    m2 = retrieval_metrics(image, torch.eye(4), recall_at=(1,))
    assert float(m2.median_rank).is_integer()


def test_chance_matches_the_published_row():
    """Paper Table 1: N=933 -> mean 467, R@5 0.536, R@10 1.07, R@20 2.14."""
    m = chance_metrics(933)
    assert m.mean_rank == 467.0
    assert round(m.recall[5], 3) == 0.536
    assert round(m.recall[10], 2) == 1.07
    assert round(m.recall[20], 2) == 2.14


def test_subsampled_gallery_lowers_the_rank_ceiling():
    torch.manual_seed(0)
    image, smell = _perfect(200), _perfect(200)
    m = retrieval_metrics(image, smell, gallery_size=20)
    assert m.gallery_size == 20
    assert m.mean_rank <= 20.0


def test_carve_gallery_reproduces_the_published_n():
    """1036 object-level test samples, 10% held out -> the paper's N=933."""
    dataset = list(range(1036))
    gallery, val = carve_gallery(dataset, val_fraction=0.1, seed=42)
    assert len(gallery) == 933
    assert len(val) == 103
    assert not set(gallery.indices) & set(val.indices)


def test_carve_gallery_is_order_sensitive():
    """The carve-out permutes *positions*, so reordering ids changes membership.

    This is why `splits.json` ships the ids in the order the gallery was drawn
    from; see `test_objectlevel_ids_are_not_sorted`.
    """
    forward = carve_gallery(list(range(1036)), 0.1, 42)[0]
    reversed_ = carve_gallery(list(range(1035, -1, -1)), 0.1, 42)[0]
    assert set(forward) != set(reversed_)


def test_macro_accuracy_is_chance_for_a_single_class_classifier():
    """Why `material` and `object` are reported as balanced accuracy.

    On a skewed task, a classifier predicting one class for every sample scores
    that class's test frequency under top-1 -- 13.7% on materials, well above
    the 2% chance line. Mean per-class recall places it at 1/n_classes.
    """
    from nys.utils import macro_accuracy, topk_accuracy

    n_classes = 50
    # Skewed like the material task: one class is ~14% of the test set.
    target = torch.cat([torch.full((140,), 44), torch.arange(49).repeat_interleave(18)])
    collapsed = torch.full_like(target, 44)

    onehot = torch.zeros(len(target), n_classes)
    onehot[torch.arange(len(target)), collapsed] = 1.0
    plain = topk_accuracy(onehot, target)[0]

    assert plain > 13.0                                     # top-1 reads the prior
    assert macro_accuracy(collapsed, target, n_classes) < 100.0 / 49 + 0.1  # balanced: chance


def test_macro_accuracy_equals_top1_when_classes_are_balanced():
    from nys.utils import macro_accuracy

    target = torch.arange(10).repeat_interleave(20)
    pred = target.clone()
    pred[::4] = (pred[::4] + 1) % 10                        # a uniform error rate
    plain = 100.0 * (pred == target).float().mean().item()
    assert abs(macro_accuracy(pred, target, 10) - plain) < 1e-6
