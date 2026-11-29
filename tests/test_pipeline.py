import s1  # noqa: F401
from s1.closed_loop import run_scenario
from s1.pipeline import EveryN, PipelineController, forecast_line, pipeline_question
from test_render import pol


def est(med, lo, hi):
    return {"median": med, "p10": lo, "p90": hi}


class FakeClairic:
    throttle = None

    def __init__(self):
        self.calls = 0

    def extract(self, state, fields):
        self.calls += 1
        good = "A share" in state  # pretend any change to A's share helps
        ans = {}
        for name in fields:
            m, step = name.split("__")
            if m == "a_p99_ms":
                ans[name] = est(5.0 if good else 30.0, 3.0, 60.0)
            elif m == "a_queue_len":
                ans[name] = est(2.0, 1.0, 5.0)
            else:
                ans[name] = est(800.0, 700.0, 900.0)
        return {"answers": ans, "_meta": {"wall_s": 0.01, "usage": {"input_tokens": 100}}}


class FailingClef:
    throttle = None

    def ask(self, state, questions):
        return {"answers": {}, "_meta": {"wall_s": 0.01, "usage": {"input_tokens": 50}, "error": "boom"}}


def test_forecast_line_and_question():
    p = {m: {"median": [1, 2], "p10": [1, 1], "p90": [3, 3]} for m in ("a_p99_ms", "a_queue_len", "b_rate",
                                                                         "c_work_core_ms")}
    assert "80% range 1-3" in forecast_line(p)
    q, ids = pipeline_question(pol(), [pol(), pol(a_share=55)], [p, p], seed=0)
    assert all("predicted in 1.5 s" in c for c in q["best_policy"]["criteria"].values())


def test_rule_pipeline_calls_clairic_k_times_per_decision():
    fc = FakeClairic()
    r = run_scenario(lambda spec: PipelineController(spec, fc, mode="rule", every=2), 1150, duration_s=8.0)
    assert r["windows"] == 16 and r["model_calls"] == fc.calls > 0


def test_fallback_to_r6_on_clef_error():
    ctrl = {}

    def make(spec):
        ctrl["c"] = PipelineController(spec, FakeClairic(), clef=FailingClef(), mode="clef", every=1)
        return ctrl["c"]
    r = run_scenario(make, 1150, duration_s=6.0)
    assert r["windows"] == 12


def test_every_n_holds_policy_between_decisions():
    class Count:
        calls = 0

        def decide(self, tel, current, history):
            Count.calls += 1
            return current, {}
    run_scenario(lambda spec: EveryN(Count(), 4), 1150, duration_s=10.0)
    assert Count.calls == 9 + 2  # every window up to the 9th, then steps 13 and 17 (every 4th step)
