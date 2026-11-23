"""Detection-quality metrics used by the proposal's evaluation criteria.

All functions take episode-level arrays unless stated otherwise:

* ``auroc`` / ``auprc`` — ranking quality of episode-level failure prediction
* ``fpr_at_tpr`` — false-positive rate at a fixed true-positive rate
* ``tpr_at_fpr`` — power at the conformal operating point
* ``bootstrap_ci`` — confidence intervals over episodes
"""

from typing import Dict, Optional, Sequence, Tuple

import numpy as np


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """1-based average ranks (ties share their mean rank)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    sorted_x = x[order]
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Area under the ROC curve (Mann-Whitney statistic, tie-aware)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auprc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Average precision (area under the precision-recall curve)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    n_pos = int(labels.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    tp = np.cumsum(labels)
    precision = tp / np.arange(1, labels.size + 1)
    recall = tp / n_pos
    ap, prev_recall = 0.0, 0.0
    for p, r in zip(precision, recall):
        ap += p * (r - prev_recall)
        prev_recall = r
    return float(ap)


def roc_curve(
    scores: Sequence[float], labels: Sequence[int], n_points: int = 200
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ROC curve points ``(fpr, tpr, thresholds)``."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    thresholds = np.unique(
        np.quantile(scores, np.linspace(0, 1, min(n_points, scores.size)))
    )[::-1]
    n_pos = max(int(labels.sum()), 1)
    n_neg = max(int((~labels).sum()), 1)
    fpr, tpr = [], []
    for t in thresholds:
        pred = scores >= t
        tpr.append(float((pred & labels).sum() / n_pos))
        fpr.append(float((pred & ~labels).sum() / n_neg))
    return np.asarray(fpr), np.asarray(tpr), thresholds


def pr_curve(
    scores: Sequence[float], labels: Sequence[int], n_points: int = 200
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision-recall curve points ``(recall, precision, thresholds)``."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    thresholds = np.unique(
        np.quantile(scores, np.linspace(0, 1, min(n_points, scores.size)))
    )[::-1]
    n_pos = max(int(labels.sum()), 1)
    recall, precision = [], []
    for t in thresholds:
        pred = scores >= t
        tp = float((pred & labels).sum())
        recall.append(tp / n_pos)
        precision.append(tp / max(float(pred.sum()), 1.0))
    return np.asarray(recall), np.asarray(precision), thresholds


def fpr_at_tpr(
    scores: Sequence[float], labels: Sequence[int], tpr_target: float = 0.9
) -> float:
    """False-positive rate when the true-positive rate first reaches ``tpr_target``."""
    fpr, tpr, _ = roc_curve(scores, labels)
    ok = np.nonzero(tpr >= tpr_target)[0]
    return float(fpr[ok[0]]) if ok.size else float("nan")


def tpr_at_fpr(
    scores: Sequence[float], labels: Sequence[int], fpr_target: float = 0.1
) -> float:
    """True-positive rate at (or below) a target false-positive rate."""
    fpr, tpr, _ = roc_curve(scores, labels)
    ok = np.nonzero(fpr <= fpr_target)[0]
    return float(tpr[ok[-1]]) if ok.size else float("nan")


def bootstrap_ci(
    values: Sequence[float],
    stat=np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Bootstrap confidence interval ``(point, low, high)`` over episodes."""
    values = np.asarray([v for v in values if v is not None and np.isfinite(v)])
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    stats = stat(values[idx], axis=1)
    return (
        float(stat(values)),
        float(np.quantile(stats, alpha / 2)),
        float(np.quantile(stats, 1 - alpha / 2)),
    )


def bootstrap_metric_ci(
    scores: Sequence[float],
    labels: Sequence[int],
    metric=auroc,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Bootstrap CI of a ranking metric over episodes."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    if scores.size == 0 or len(np.unique(labels)) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, scores.size, size=scores.size)
        if len(np.unique(labels[idx])) < 2:
            continue
        stats.append(metric(scores[idx], labels[idx]))
    point = metric(scores, labels)
    if not stats:
        return float(point), float("nan"), float("nan")
    return (
        float(point),
        float(np.quantile(stats, alpha / 2)),
        float(np.quantile(stats, 1 - alpha / 2)),
    )


def summarize(
    scores: Sequence[float], labels: Sequence[int], fpr_target: float = 0.1
) -> Dict[str, Optional[float]]:
    """All headline numbers for one (policy, signal, shift) cell."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    out = {
        "n": int(scores.size),
        "n_fail": int(labels.sum()),
        "auroc": auroc(scores, labels),
        "auprc": auprc(scores, labels),
        "fpr_at_tpr90": fpr_at_tpr(scores, labels, 0.9),
        "tpr_at_fpr10": tpr_at_fpr(scores, labels, fpr_target),
    }
    return {
        k: (None if isinstance(v, float) and not np.isfinite(v) else v)
        for k, v in out.items()
    }

