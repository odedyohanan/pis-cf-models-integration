import numpy as np

import s1  # noqa: F401
from s1.clef_tasks import (_render_pairs, action_question, choice_probabilities, chosen_index, future_text, noul,
                           trouble_questions)
from test_render import pol


def cands():
    return [pol(a_share=40), pol(a_share=55), pol(a_share=70), pol(a_cpus=(0, 1, 2), b_cpus=(3, 4, 5, 6, 7))]


def test_action_question_has_k_options_and_maps_back():
    q, ids = action_question(pol(), cands(), seed=3)
    crit = q["best_policy"]["criteria"]
    assert len(crit) == 4 and sorted(ids.values()) == [0, 1, 2, 3]
    assert crit[[k for k, v in ids.items() if v == 0][0]] == "next policy: no change"


def test_option_order_is_shuffled_but_stable():
    _, a = action_question(pol(), cands(), seed=3)
    _, b = action_question(pol(), cands(), seed=3)
    assert a == b
    orders = {tuple(action_question(pol(), cands(), seed=s)[1].values()) for s in range(10)}
    assert len(orders) > 1


def test_criteria_mention_slo():
    q, _ = action_question(pol(), cands(), seed=0)
    assert "10 ms" in q["best_policy"]["instructions"]


def test_answer_helpers():
    _, ids = action_question(pol(), cands(), seed=1)
    oid = [k for k, v in ids.items() if v == 2][0]
    ans = {"choice": oid, "probabilities": {k: (0.7 if k == oid else 0.1) for k in ids}}
    assert chosen_index(ans, ids) == 2
    p = choice_probabilities(ans, ids)
    assert p[2] == 0.7 and np.isclose(p.sum(), 1.0)
    assert noul({"type": "noul", "noul": 0.7}) == 0.7
    assert chosen_index(None, ids) is None


def test_trouble_questions_types():
    q = trouble_questions()
    assert q["trouble_now"]["type"] == "noul" and q["severity"]["type"] == "score"


def test_future_text_flags_slo():
    pred = {"a_p99_ms": np.array([5.0, 12.0]), "a_queue_len": np.array([3, 40]), "b_rate": np.array([800, 700]),
            "c_work_core_ms": np.array([300, 200])}
    t = future_text(pred, 2, "Prediction")
    assert "1 s from now" in t and "ABOVE the SLO" in t


def test_render_pairs_shift_policy():
    view = [({"i": 0}, "p_after_0"), ({"i": 1}, "p_after_1"), ({"i": 2}, "current")]
    assert _render_pairs(view)[1:] == [({"i": 1}, "p_after_0"), ({"i": 2}, "p_after_1")]


class FakeClef:
    """Always picks the candidate listed as policy_2; records nothing else."""
    throttle = None

    def ask(self, state, questions):
        return {"answers": {"best_policy": {"choice": "policy_2", "probabilities": {}}},
                "_meta": {"wall_s": 0.01, "cached": False, "usage": {"input_tokens": 123}}}


def test_clef_controller_closed_loop_short():
    from s1.clef_tasks import ClefController
    from s1.closed_loop import run_scenario
    r = run_scenario(lambda spec: ClefController(spec, clef=FakeClef()), 1150, duration_s=6.0)
    assert r["windows"] == 12
    assert 1 <= r["model_calls"] <= 12 - 8  # needs > 8 windows of history and > 1 distinct candidate
    assert r["input_tokens"] == 123 * r["model_calls"]
