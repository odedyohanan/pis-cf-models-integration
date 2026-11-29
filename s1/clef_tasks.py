"""E1 building blocks: Clef as a judge of states and as a chooser of actions.

- `trouble_questions`: four questions about the current state (now and the next 10 s).
- `action_question`: one `choice` question whose options are the candidate policies, described as changes
  against the current policy. Options are listed in a shuffled order (seeded) so that "first option" never
  means "R6's choice".
- `future_text`: a short description of a predicted future, used to ask Clef about predicted states.
- `step_a_choice`: what the original architecture (Step A: GRU ensemble + evaluator) picks among the same
  candidates, for comparison.
- `ClefController`: Clef chooses the policy every window in a closed loop.
"""
from __future__ import annotations

import time

import numpy as np

from s1.render import SLO_P99_MS, _r, render_diff, render_words

GOAL = ("Goal, in order of importance: (1) keep workload A's p99 latency at most 10 ms and its queue small; "
        "(2) train as many B batches as possible; (3) do as much C work as possible. Changing the policy "
        "has a small cost.")


def trouble_questions() -> dict:
    return {
        "trouble_now": {"type": "noul", "instructions": "Is the system in trouble now: is workload A breaking its "
                                                        "10 ms p99 SLO or building an overdue queue?"},
        "incident_soon": {"type": "noul", "instructions": "Will workload A break its SLO in most windows of the "
                                                          "next 10 seconds if nothing changes?"},
        "severity": {"type": "score", "instructions": "How bad is the situation of workload A now?",
                     "criteria": ["fine", "slightly stressed", "stressed", "SLO broken", "SLO badly broken"]},
        "at_risk": {"type": "choice", "instructions": "Which workload is most at risk of missing its goal?",
                    "criteria": {"A": "the latency-critical service", "B": "GPU training",
                                 "C": "best-effort work", "none": "no workload is at risk"}},
    }


def noul(answer: dict | None) -> float:
    """P(true) of a `noul` answer; NaN when missing."""
    return float(answer["noul"]) if answer else float("nan")


def expected_score(answer: dict | None) -> float:
    return float(answer["score"]) if answer else float("nan")


def option_order(k: int, seed: int) -> list[int]:
    """Shuffled listing order of k candidates (stable per state)."""
    return [int(i) for i in np.random.default_rng(seed).permutation(k)]


def action_question(current: dict, candidates: list[dict], seed: int) -> tuple[dict, dict[str, int]]:
    """A `choice` question over the candidates. Returns (question, option id -> candidate index)."""
    order = option_order(len(candidates), seed)
    ids = {f"policy_{n + 1}": i for n, i in enumerate(order)}
    criteria = {oid: f"next policy: {render_diff(current, candidates[i])}" for oid, i in ids.items()}
    return ({"best_policy": {"type": "choice", "instructions": "Which next policy is best for the next 1.5 s? "
                                                               + GOAL, "criteria": criteria}}, ids)


def chosen_index(answer: dict | None, ids: dict[str, int]) -> int | None:
    if not answer:
        return None
    return ids[answer["choice"]]


def choice_probabilities(answer: dict | None, ids: dict[str, int]) -> np.ndarray:
    """Probability per candidate index (NaN when missing)."""
    p = np.full(len(ids), np.nan)
    if answer:
        for oid, i in ids.items():
            p[i] = answer["probabilities"][oid]
    return p


def future_text(pred: dict, step: int, label: str) -> str:
    """One sentence describing a predicted window `step` (1-based) ahead, from metric arrays."""
    i = step - 1
    p99 = float(pred["a_p99_ms"][i])
    over = " (ABOVE the SLO)" if p99 > SLO_P99_MS else ""
    return (f"{label} for {0.5 * step:g} s from now, if the current policy is kept: A p99 latency "
            f"{_r(p99)} ms{over}, {_r(float(pred['a_queue_len'][i]))} A requests waiting, "
            f"B trains {_r(float(pred['b_rate'][i]))} batches/s, C does {_r(float(pred['c_work_core_ms'][i]))} "
            f"core-ms of work.")


def branch_mean(state, cand: int) -> dict:
    """True future (mean over branches) per metric, arrays over the horizon."""
    from s1.states import METRICS
    m = state.branch[cand].mean(axis=0)
    return {name: m[:, j] for j, name in enumerate(METRICS)}


def trouble_at(state, cand: int, step: int) -> bool:
    """Truth for a future window: A breaks SLO v2 in most branches at that step."""
    from s1.states import METRICS
    return bool(state.branch[cand][:, step - 1, METRICS.index("a_slo_v2")].mean() > 0.5)


# --------------------------------------------------------------------------- the original architecture

_ENS = {}


def step_a_choice(state) -> int:
    """Step A's pick among the state's candidates (ensemble of 5 GRUs + evaluator; fallback -> 0 = R6)."""
    import json

    from pis.ensemble import Ensemble
    from pis.evaluator import choose, score_candidates
    from s1.states import ROOT, controller_history, spec_of, step_a_params
    if "e" not in _ENS:
        cfg = json.loads((ROOT / "foundation/configs/step_a.json").read_text())
        _ENS["e"] = Ensemble.from_paths(cfg["members"])
    ens, p = _ENS["e"], step_a_params()
    roll = ens.rollout_batch(controller_history(state), state.candidates, state.known, p.horizon_h)
    scores, dis = score_candidates(spec_of(state), roll, state.candidates, state.current, p,
                                   train_std=ens.train_std)
    d = choose(scores, dis, p)
    return 0 if d.fallback else d.chosen


# --------------------------------------------------------------------------- closed loop

class ClefController:
    """Every window: R6 proposes candidates (greedy + samples + keep-current), Clef picks one.

    Until more than 8 windows of history exist, and when Clef fails, R6's greedy policy is used.
    """

    def __init__(self, spec, clef=None, m: int = 4, seed: int = 0, history: int = 8):
        from pis.adapters import BaseScheduler, known_of
        from s1.models import Clef
        self.base = BaseScheduler("models/rl_r6/final.pt", spec)
        self.known, self.m, self.history = known_of(spec), m, history
        self.rng = np.random.default_rng(seed)
        self.clef = clef or Clef()
        self.calls = 0
        self.tokens = 0
        self.step = 0

    def decide(self, tel: dict, current: dict, history: list[tuple[dict, dict]]) -> tuple[dict, dict]:
        from pis.candidates import candidates_from
        t0 = time.perf_counter()
        greedy, samples = self.base.propose(tel, current, self.m, self.rng)
        cands = candidates_from(greedy, samples, current)
        self.step += 1
        info = {"fallback": True, "model_calls": 0, "input_tokens": 0}
        policy = greedy
        if len(history) > self.history and len(cands) > 1:
            pairs = _render_pairs(history)[-self.history:]
            q, ids = action_question(current, cands, seed=self.step)
            rest0 = self.clef.throttle.rested_s if self.clef.throttle is not None else 0.0
            r = self.clef.ask(render_words(pairs, self.known), q)
            rest = (self.clef.throttle.rested_s if self.clef.throttle is not None else 0.0) - rest0
            k = chosen_index(r["answers"].get("best_policy"), ids)
            tokens = r["_meta"]["usage"].get("input_tokens", 0) or 0
            self.calls += 1
            self.tokens += tokens
            info = {"fallback": k is None, "model_calls": 1, "input_tokens": tokens,
                    "clef_s": r["_meta"]["wall_s"], "cached": r["_meta"]["cached"]}
            if k is not None:
                policy = cands[k]
                info["chose_greedy"] = k == 0
        else:
            rest = 0.0
        info["wall_s"] = time.perf_counter() - t0 - rest  # decision time without the GPU's rest pauses
        info["decide_ms"] = info["wall_s"] * 1000.0
        return policy, info


def _render_pairs(view: list[tuple[dict, dict]]) -> list[tuple[dict, dict]]:
    """Controller view (tel_i, policy chosen after tel_i) -> renderer view (tel_i, policy in force in i).

    The policy in force during window i is the one chosen after window i-1; the current (last) policy is
    already the one chosen after the previous window, so shift by one.
    """
    tels = [t for t, _ in view]
    pols = [view[0][1]] + [p for _, p in view[:-1]]
    return list(zip(tels, pols))
