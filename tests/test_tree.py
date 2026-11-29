import numpy as np

import s1  # noqa: F401
from s1.tree import WEIGHTS, candidate_value, choose, scenarios


def pred(p99, q=(1, 2, 4), b=(800, 900, 1000), c=(100, 200, 300)):
    def m(x):
        lo, mid, hi = x
        return {"p10": [lo, lo], "median": [mid, mid], "p90": [hi, hi]}
    return {"a_p99_ms": m(p99), "a_queue_len": m(q), "b_rate": m(b), "c_work_core_ms": m(c)}


def test_scenarios_bad_tail_is_bad():
    s = scenarios(pred((3, 6, 30)), {"a_service_ms": 1.0})
    assert s["high"]["a.p99_ms"] == 30 and s["high"]["b.rate"] == 800
    assert s["low"]["a.p99_ms"] == 3 and s["low"]["b.rate"] == 1000
    assert s["high"]["a.queue_work_ms"] == 4.0


def test_worst_case_picks_safe_candidate():
    risky = {"low": 30.0, "mid": 25.0, "high": -40.0}
    safe = {"low": 20.0, "mid": 18.0, "high": 15.0}
    vals = np.array([candidate_value(x, "worst") for x in (risky, safe)])
    assert choose(vals) == 1
    vals = np.array([candidate_value(x, "median") for x in (risky, safe)])
    assert choose(vals) == 0


def test_expected_weights_sum_to_one():
    assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-12


def test_choose_ignores_nan_and_breaks_ties_low():
    assert choose(np.array([np.nan, 1.0, 1.0])) == 1
