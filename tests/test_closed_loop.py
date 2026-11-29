import s1  # noqa: F401
from s1.closed_loop import CLOSED_LOOP_SEEDS, R6Controller, run_scenario


def test_run_scenario_r6_matches_foundation():
    from pis.runner import run_arm
    mine = run_scenario(R6Controller, 1150)
    ref = run_arm("base_r6", 1150, {"base_r6": {"kind": "base", "checkpoint": "models/rl_r6/final.pt"}}, 60.0)
    assert not ref["failed"]
    assert abs(mine["value_per_s"] - ref["metrics"]["value_per_s"]) <= 1e-9
    assert mine["slo_v2_pct"] == ref["metrics"]["slo_v2_pct"] and mine["windows"] == 120
    assert 0.0 < mine["cpu_util_mean"] <= 1.0
    assert 0.0 < mine["decide_p50_ms"] <= mine["decide_p95_ms"]
    assert mine["model_calls"] == 0 and mine["input_tokens"] == 0


def test_closed_loop_seeds_are_development():
    assert CLOSED_LOOP_SEEDS == list(range(1150, 1160))
