"""E3: a small decision tree built from Clairic's predicted scenarios.

For every candidate policy, Clairic's estimates (E2) give three futures 1.5 s ahead:
  low  = the good tail (p10 latency/queue, p90 B and C work),
  mid  = the medians,
  high = the bad tail (p90 latency/queue, p10 B and C work).
Each future is scored with the same objective as everywhere else (Step A's score), giving a depth-1 tree:

            state
      ┌───────┼───────┐
    cand 0  cand 1 ... cand K-1          (decision: which policy)
    ┌─┼─┐   ┌─┼─┐
   lo mid hi lo mid hi                   (chance: which future, weights 0.25 / 0.5 / 0.25)

Decision rules: "expected" (weighted mean), "worst" (the high branch only), "median" (the mid branch only).
"""
from __future__ import annotations

import numpy as np

WEIGHTS = {"low": 0.25, "mid": 0.5, "high": 0.25}
STEP_INDEX = 1  # STEPS = (1, 3, 10, 20): index 1 = 1.5 s ahead, Step A's horizon


def scenarios(pred: dict[str, dict], known: dict, i: int = STEP_INDEX) -> dict[str, dict]:
    """Three telemetry-like states from Clairic's quantiles. `pred[metric]` has median/p10/p90 lists.

    A's queued work (used by the objective) is approximated as queue length x A's mean service time.
    """
    svc = float(known.get("a_service_ms", 1.0))

    def pick(metric, q):
        return float(pred[metric][q][i])

    out = {}
    for name, bad, good in (("low", "p10", "p90"), ("mid", "median", "median"), ("high", "p90", "p10")):
        q = pick("a_queue_len", bad)
        out[name] = {"a.p99_ms": pick("a_p99_ms", bad), "a.queue_work_ms": q * svc,
                     "b.rate": pick("b_rate", good), "c.work_core_ms": pick("c_work_core_ms", good)}
    return out


def score_scenarios(spec, scen: dict[str, dict], params) -> dict[str, float]:
    from pis.reward import queue_penalty, reward_from_state
    return {k: float(reward_from_state(spec, st, spec.policy_period_s, params.slo_lam) - queue_penalty(spec, st, params.mu))
            for k, st in scen.items()}


def candidate_value(scores: dict[str, float], rule: str) -> float:
    if rule == "expected":
        return sum(WEIGHTS[k] * v for k, v in scores.items())
    if rule == "worst":
        return scores["high"]
    if rule == "median":
        return scores["mid"]
    raise ValueError(rule)


def choose(values: np.ndarray) -> int:
    """Best candidate; NaN values never win; ties go to the lowest index (R6's greedy is index 0)."""
    v = np.where(np.isfinite(values), values, -np.inf)
    return int(np.argmax(v))
