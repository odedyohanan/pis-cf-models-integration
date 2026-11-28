import numpy as np
import pytest

from s1.metrics import (bootstrap_ci, brier, coverage, mae, recall_at_fa, regret, roc_auc, top1,
                        would_be_cost)


class _S:
    scores = np.array([1.0, 3.0, 2.0, 3.0, 0.5])
    best = 1


def test_recall_at_fa_perfect():
    assert recall_at_fa([0.1, 0.2, 0.3, 0.8, 0.9], [0, 0, 0, 1, 1]) == 1.0


def test_recall_at_fa_limited_by_false_alarms():
    # 10 negatives, one of them (0.7) above the lower positive (0.5)
    s = [0.0] * 9 + [0.7] + [0.9, 0.5]
    y = [0] * 10 + [1, 1]
    assert recall_at_fa(s, y, fa=0.0) == 0.5 and recall_at_fa(s, y, fa=0.1) == 1.0


def test_roc_auc():
    assert roc_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert roc_auc([0.5, 0.5], [0, 1]) == 0.5
    assert np.isnan(roc_auc([0.1, 0.2], [0, 0]))


def test_brier_and_mae():
    assert brier([1.0, 0.0, 0.5], [1, 0, 1]) == pytest.approx(0.25 / 3)
    assert mae([1, 2, 3], [2, 2, 5]) == pytest.approx(1.0)


def test_coverage_half():
    assert coverage([0, 0, 0, 0], [1, 1, 1, 1], [0.5, 2.0, 1.0, -1.0]) == 0.5


def test_regret_zero_for_best():
    assert regret(1, _S) == 0.0 and regret(0, _S) == 2.0
    assert top1(3, _S) and not top1(2, _S)


def test_bootstrap_ci():
    m, lo, hi = bootstrap_ci(np.arange(100.0))
    assert m == 49.5 and lo < m < hi
    assert bootstrap_ci([1.0, 1.0, 1.0]) == (1.0, 1.0, 1.0)


def test_would_be_cost():
    assert would_be_cost(1_000_000) == pytest.approx(0.24)
