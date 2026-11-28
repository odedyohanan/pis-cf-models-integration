"""E3/E5 closed loops: Clairic predicts the future of each candidate, then a rule (E3) or Clef (E5) chooses.

    simulator telemetry ─► R6 proposes candidates ─► Clairic: estimates for each candidate (1.5 s ahead)
                                                          │
                              ┌───────────────────────────┴──────────────┐
                    mode "rule": tree of scenarios (s1.tree)    mode "clef": Clef reads the state and every
                                                                candidate with its forecast, picks one
                              └───────────────────────────┬──────────────┘
                                                  policy applied to the simulator

Decisions are made every `every` windows (model calls take seconds); in between the policy is kept.
Until more than 8 windows of history exist, and when a model call fails, R6's greedy policy is used.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from s1.clairic_tasks import TARGETS, clairic_state, forecast_fields, parse_forecast
from s1.clef_tasks import GOAL, _render_pairs, chosen_index, option_order
from s1.render import _r, render_diff, render_words
from s1.tree import candidate_value, choose, scenarios, score_scenarios

PIPE_STEPS = (1, 3)   # 0.5 s and 1.5 s ahead; index 1 is what the rule and Clef use


def forecast_line(pred: dict) -> str:
    p99, q = pred["a_p99_ms"], pred["a_queue_len"]
    return (f"predicted in 1.5 s: A p99 {_r(p99['median'][1])} ms (80% range {_r(p99['p10'][1])}-"
            f"{_r(p99['p90'][1])}), {_r(q['median'][1])} A requests waiting, B {_r(pred['b_rate']['median'][1])} "
            f"batches/s, C {_r(pred['c_work_core_ms']['median'][1])} core-ms")


def pipeline_question(current: dict, cands: list[dict], preds: list[dict], seed: int) -> tuple[dict, dict]:
    order = option_order(len(cands), seed)
    ids = {f"policy_{n + 1}": i for n, i in enumerate(order)}
    crit = {oid: f"next policy: {render_diff(current, cands[i])}; {forecast_line(preds[i])}" for oid, i in ids.items()}
    return ({"best_policy": {"type": "choice", "instructions": "Which next policy is best for the next 1.5 s? "
                             "Each option shows a forecast made by another model. " + GOAL, "criteria": crit}}, ids)


class PipelineController:
    def __init__(self, spec, clairic, clef=None, mode: str = "rule", rule: str = "expected", every: int = 4,
                 m: int = 4, seed: int = 0, history: int = 8):
        from pis.adapters import BaseScheduler, known_of
        from s1.states import step_a_params
        if mode not in ("rule", "clef"):
            raise ValueError(mode)
        self.spec, self.clairic, self.clef, self.mode, self.rule = spec, clairic, clef, mode, rule
        self.every, self.m, self.history = every, m, history
        self.base = BaseScheduler("models/rl_r6/final.pt", spec)
        self.known = known_of(spec)
        self.params = step_a_params()
        self.rng = np.random.default_rng(seed)
        self.step = 0
        self.fields = forecast_fields(PIPE_STEPS)

    def _rested(self) -> float:
        return sum(mdl.throttle.rested_s for mdl in (self.clairic, self.clef)
                   if mdl is not None and getattr(mdl, "throttle", None) is not None)

    def decide(self, tel: dict, current: dict, history: list[tuple[dict, dict]]) -> tuple[dict, dict]:
        from pis.candidates import candidates_from
        t0, rest0 = time.perf_counter(), self._rested()
        self.step += 1
        info = {"model_calls": 0, "input_tokens": 0, "fallback": False, "decided": False}
        greedy, samples = self.base.propose(tel, current, self.m, self.rng)
        policy = current
        if len(history) <= self.history:
            policy, info["fallback"] = greedy, True
        elif (self.step - 1) % self.every == 0:
            info["decided"] = True
            cands = candidates_from(greedy, samples, current)
            policy = self._choose(history, current, cands, info) if len(cands) > 1 else cands[0]
        info["wall_s"] = time.perf_counter() - t0 - (self._rested() - rest0)
        info["decide_ms"] = info["wall_s"] * 1000.0
        return policy, info

    def _choose(self, history, current, cands, info) -> dict:
        pairs = _render_pairs(history)[-self.history:]
        st = SimpleNamespace(history=pairs, known=self.known, current=current, candidates=cands)
        preds = []
        for k in range(len(cands)):
            r = self.clairic.extract(clairic_state(st, k), self.fields)
            info["model_calls"] += 1
            info["input_tokens"] += r["_meta"]["usage"].get("input_tokens", 0) or 0
            preds.append({m: {q: v.tolist() for q, v in parse_forecast(r["answers"], m, PIPE_STEPS).items()}
                          for m in TARGETS})
        if self.mode == "rule":
            vals = np.array([candidate_value(score_scenarios(self.spec, scenarios(p, self.known), self.params),
                                             self.rule) for p in preds])
            k = choose(vals)
            if not np.isfinite(vals[k]):
                info["fallback"] = True
                return cands[0]
        else:
            q, ids = pipeline_question(current, cands, preds, seed=self.step)
            r = self.clef.ask(render_words(pairs, self.known), q)
            info["model_calls"] += 1
            info["input_tokens"] += r["_meta"]["usage"].get("input_tokens", 0) or 0
            k = chosen_index(r["answers"].get("best_policy"), ids)
            if k is None:
                info["fallback"] = True
                return cands[0]
        info["chosen"] = int(k)
        info["chose_greedy"] = k == 0
        return cands[k]


class EveryN:
    """Run an inner controller only every n windows (R6/Clef-alone at the pipeline's decision rate)."""

    def __init__(self, inner, n: int, history: int = 8):
        self.inner, self.n, self.history, self.step = inner, n, history, 0

    def decide(self, tel, current, history):
        self.step += 1
        if len(history) > self.history and (self.step - 1) % self.n != 0:
            return current, {"model_calls": 0, "input_tokens": 0, "wall_s": 0.0, "decide_ms": 0.0}
        return self.inner.decide(tel, current, history)
