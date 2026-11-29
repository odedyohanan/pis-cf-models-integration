"""The state bank on a tiny bank: 1 normal + 1 degraded seed, 2 states each, B = 2, H = 4, short episodes."""
import numpy as np
import pytest

import s1  # noqa: F401
from s1.states import (METRICS, BankConfig, controller_history, load_states, make_bank, objective, onset_flags,
                       split_of, spec_of)

TINY = BankConfig(b=2, h=4, normal_per_seed=2, degraded_per_seed=2, normal_s=10.0, degraded_s=15.0)


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    root = tmp_path_factory.mktemp("bank")
    make_bank(root, [1100], [3104], TINY, log=lambda m: None)
    return root, load_states(root)


def test_tiny_bank_shapes(bank):
    _, states = bank
    assert len(states) == 4 and {s.kind for s in states} == {"normal", "degraded"}
    for s in states:
        assert s.branch.shape == (5, 2, 4, len(METRICS))
        assert len(s.history) == 8 and len(s.candidates) == 5 and s.scores.shape == (5,)
        assert s.best == int(np.argmax(s.scores))
        assert len(controller_history(s)) == 8


def test_branches_redraw_randomness(bank):
    _, states = bank
    for s in states:
        assert not np.array_equal(s.branch[0, 0], s.branch[0, 1])


def test_keep_current_is_last(bank):
    from pis.candidates import policy_key
    _, states = bank
    for s in states:
        assert policy_key(s.candidates[-1]) == policy_key(s.current)
        assert s.cand_source[0] == "greedy" and s.cand_source[-1] == "current"
        mid = {policy_key(p) for p in s.candidates[1:-1]}
        assert len(mid) == 3 and not mid & {policy_key(s.candidates[0]), policy_key(s.current)}


def test_scores_are_the_objective(bank):
    _, states = bank
    s = states[0]
    assert s.scores[2] == pytest.approx(objective(spec_of(s), s.branch[2]))


def test_objective_known_value():
    spec = spec_of(type("S", (), {"seed": 1100})())
    br = np.zeros((2, 4, len(METRICS)))
    br[..., METRICS.index("a_p99_ms")] = 2 * spec.a.slo_p99_ms        # overshoot clipped at 1
    br[..., METRICS.index("c_work_core_ms")] = 1000.0
    want = spec.c.value_per_core_ms * 1000.0 / spec.policy_period_s / 1000.0 - 40.0
    assert objective(spec, br) == pytest.approx(want)
    br[..., METRICS.index("a_queue_work_ms")] = spec.a.slo_p99_ms     # queue penalty 8 x 1
    assert objective(spec, br) == pytest.approx(want - 8.0)


def test_gru_future(bank):
    from s1.states import gru_future
    _, states = bank
    for s in (states[0], states[-1]):
        f = gru_future(s, 0, 3)
        assert f["in_training_range"] == (s.kind == "normal")
        assert f["a_p99_ms"].shape == (3,) and np.isfinite(f["value_s"]).all()


def test_onset_label_matches_rule():
    viol = np.zeros(120, dtype=bool)
    viol[40:60] = True                                  # a run of 20 >= k = 19 -> incident onset at 40
    flags = onset_flags(viol, np.zeros(120, dtype=bool), [19, 20, 30, 39, 40, 60])
    assert flags == [False, True, True, True, False, False]
    viol2 = np.zeros(120, dtype=bool)
    viol2[40:50] = True                                 # too short, no majority: no incident
    assert onset_flags(viol2, np.zeros(120, dtype=bool), [30]) == [False]


def test_split_by_seed(bank):
    assert [split_of(s) for s in (1100, 1104, 1109, 3104)] == ["train", "test", "test", "test"]
    _, states = bank
    assert all(s.split == split_of(s.seed) for s in states)


def test_resume_skips_done_shards(bank, monkeypatch):
    import pis.adapters
    import pis.phase_b.scenarios
    root, states = bank
    calls = []

    def counting(*a, **k):
        calls.append(1)
        raise AssertionError("simulator built on resume")

    monkeypatch.setattr(pis.adapters, "simulator_class", counting)
    monkeypatch.setattr(pis.phase_b.scenarios, "simulator_class", counting)
    make_bank(root, [1100], [3104], TINY, log=lambda m: None)
    assert calls == []
    assert [s.sid for s in load_states(root)] == [s.sid for s in states]


def test_pre_onset_only_picks_only_before_onsets():
    from s1.states import BankConfig, _pick_degraded
    cfg = BankConfig(pre_onset_only=True, degraded_per_seed=2)
    picks = _pick_degraded([100], 600, cfg, seed=1)
    assert len(picks) == 2 and all(80 <= t < 100 for t in picks)
    assert _pick_degraded([], 600, cfg, seed=1) == []
