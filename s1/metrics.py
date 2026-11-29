"""Shared metrics for the experiments: detection, calibration, intervals, decisions, cost."""
from __future__ import annotations

import numpy as np


def _xy(scores, labels) -> tuple[np.ndarray, np.ndarray]:
    s, y = np.asarray(scores, dtype=float), np.asarray(labels, dtype=bool)
    if s.shape != y.shape or s.ndim != 1:
        raise ValueError("scores and labels must be 1-d of the same length")
    return s, y


def recall_at_fa(scores, labels, fa: float = 0.1) -> float:
    """Highest recall over thresholds `score >= thr` whose false-alarm rate (share of negatives flagged) is at
    most `fa`. nan without positives or negatives."""
    s, y = _xy(scores, labels)
    if not y.any() or y.all():
        return float("nan")
    best = 0.0
    for thr in np.unique(s):
        flag = s >= thr
        if flag[~y].mean() <= fa:
            best = max(best, float(flag[y].mean()))
    return best


def _ranks(x: np.ndarray) -> np.ndarray:
    """Ranks 1..n, ties averaged."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), float)
    r[order] = np.arange(1, len(x) + 1, dtype=float)
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def roc_auc(scores, labels) -> float:
    """Area under the ROC curve (Mann-Whitney, ties count one half). nan without both classes."""
    s, y = _xy(scores, labels)
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return float("nan")
    return float((_ranks(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def brier(p, labels) -> float:
    p, y = _xy(p, labels)
    return float(np.mean((p - y) ** 2))


def coverage(lo, hi, truth) -> float:
    """Share of truths inside [lo, hi]."""
    lo, hi, t = (np.asarray(x, dtype=float) for x in (lo, hi, truth))
    return float(np.mean((lo <= t) & (t <= hi)))


def mae(pred, truth) -> float:
    return float(np.mean(np.abs(np.asarray(pred, dtype=float) - np.asarray(truth, dtype=float))))


def regret(choice: int, state) -> float:
    """Objective of the best candidate minus that of the chosen one (>= 0)."""
    return float(state.scores[state.best] - state.scores[choice])


def top1(choice: int, state) -> bool:
    """The choice is (one of) the best; equal scores count as best."""
    return bool(state.scores[choice] >= state.scores[state.best])


def bootstrap_ci(x, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(mean, 2.5 %, 97.5 %) percentile bootstrap of the mean."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def would_be_cost(input_tokens: int, price_per_m: float = 0.24) -> float:
    """What the input tokens would cost on Workers AI, in dollars."""
    return input_tokens / 1_000_000 * price_per_m
