"""E0 building blocks: real states to probe, questions/fields with known answers, and their truth.

The truth is computed from the *rendered* values (the same rounding the model sees), so a correct reading
is an exact match, not a guess about rounding.
"""
from __future__ import annotations

import numpy as np

from s1.render import SLO_P99_MS, _r

P99_LEVELS = ["at most 5 ms", "5 to 10 ms", "10 to 20 ms", "more than 20 ms"]


# --------------------------------------------------------------------------- states

def _pairs_normal(records: list[dict]) -> list[tuple[dict, dict]]:
    """(telemetry, policy in force during that window) for a `run_scenario` result."""
    from pis.adapters import initial_policy
    applied = [initial_policy()] + [r["policy"] for r in records[:-1]]
    return [(r["tel"], p) for r, p in zip(records, applied)]


def _pairs_degraded(records: list[dict]) -> list[tuple[dict, dict]]:
    return [({k: v for k, v in r["tel"].items() if k != "phase_b"}, r["applied"]) for r in records]


def probe_states(normal_seeds=range(1100, 1105), degraded_seeds=range(3400, 3410), every: int = 12,
                 history: int = 8, per_degraded: int = 2) -> list[dict]:
    """About 50 states from R6 on normal 60 s scenarios (every `every`-th window) plus states from degraded
    300 s scenarios, picked where A's SLO is violated or about to be (so both answers occur)."""
    import pis.adapters as a
    import pis.harness as h
    from pis.phase_b.episode import run_episode
    from pis.phase_b.scenarios import scenario_for
    from pis.runner import make_controller
    out = []
    for seed in normal_seeds:
        spec = a.make_spec(seed)
        pairs = _pairs_normal(h.run_scenario(seed, h.BaseGreedyController(spec), 60.0))
        for t in range(history - 1, len(pairs), every):
            out.append({"sid": f"n{seed}-{t}", "kind": "normal", "seed": seed, "t": t,
                        "history": pairs[t - history + 1:t + 1], "known": a.known_of(spec)})
    for seed in degraded_seeds:
        sc = scenario_for(seed)
        ctrl = make_controller({"kind": "base", "checkpoint": "models/rl_r6/final.pt"}, sc.spec)
        pairs = _pairs_degraded(run_episode(sc, ctrl, "r6"))
        p99 = np.array([p[0]["a"]["p99_ms"] for p in pairs])
        hot = [t for t in range(history - 1, len(pairs)) if p99[t] > SLO_P99_MS]
        rng = np.random.default_rng(seed)
        picks = list(rng.choice(hot, size=min(per_degraded, len(hot)), replace=False)) if hot else []
        picks.append(int(rng.integers(history - 1, len(pairs))))  # plus one random window
        for t in sorted(set(int(x) for x in picks)):
            out.append({"sid": f"d{seed}-{t}", "kind": "degraded", "seed": seed, "t": t,
                        "history": pairs[t - history + 1:t + 1], "known": a.known_of(sc.spec)})
    return out


# --------------------------------------------------------------------------- Clairic: read back values

def clairic_readback_fields() -> dict:
    newest = "in the newest (last) window"
    return {
        "a_p99_ms": {"type": "number", "decimals": 1, "instructions": f"Workload A's p99 latency in ms {newest}."},
        "a_queue_len": {"type": "number", "decimals": 0,
                        "instructions": f"Number of workload A requests waiting in the queue {newest}."},
        "b_rate": {"type": "number", "decimals": 1,
                   "instructions": f"Workload B's training rate in batches per second {newest}."},
        "gpu0_temp": {"type": "number", "decimals": 1, "instructions": f"Temperature of GPU 0 in C {newest}."},
        "total_cores": {"type": "compute", "decimals": 2,
                        "instructions": f"Sum of the CPU cores used by A, B and C {newest}."},
        "p99_change": {"type": "compute", "decimals": 1,
                       "instructions": "Workload A's p99 latency in the newest window minus its p99 latency in "
                                       "the oldest shown window, in ms."},
    }


def readback_truth(history: list[tuple[dict, dict]]) -> dict:
    old, new = history[0][0], history[-1][0]
    a, b = new["a"], new["b"]
    return {
        "a_p99_ms": _r(a["p99_ms"]) if a.get("p99_valid", True) else None,
        "a_queue_len": a["queue_len"],
        "b_rate": _r(b["rate"]),
        "gpu0_temp": _r(new["gpu_temp"][0]),
        "total_cores": _r(a["cpu_cores"]) + _r(b["cpu_cores"]) + _r(new["c"]["cpu_cores"]),
        "p99_change": (_r(a["p99_ms"]) - _r(old["a"]["p99_ms"])
                       if a.get("p99_valid", True) and old["a"].get("p99_valid", True) else None),
    }


def readback_correct(name: str, value, truth) -> bool | None:
    """None when there is no truth; numbers within 1 % (or 0.15 absolute for differences)."""
    if truth is None:
        return None
    if value is None:
        return False
    tol = 0.15 if name == "p99_change" else max(0.01 * abs(truth), 0.051)
    return abs(float(value) - float(truth)) <= tol


# --------------------------------------------------------------------------- Clef: questions with known answers

def clef_known_questions() -> dict:
    return {
        "slo_now": {"type": "noul", "instructions": "Is workload A's p99 latency in the newest window above its "
                                                    "10 ms SLO?"},
        "queue_growing": {"type": "noul", "instructions": "Is workload A's queue longer in the newest window "
                                                          "than in the oldest shown window?"},
        "most_cores": {"type": "choice", "instructions": "Which workload uses the most CPU cores in the newest "
                                                         "window?",
                       "criteria": {"A": "the latency-critical service", "B": "GPU training",
                                    "C": "best-effort work"}},
        "p99_level": {"type": "score", "instructions": "How high is workload A's p99 latency in the newest window?",
                      "criteria": P99_LEVELS},
    }


def clef_truth(history: list[tuple[dict, dict]]) -> dict:
    old, new = history[0][0], history[-1][0]
    a = new["a"]
    valid = a.get("p99_valid", True)
    p99 = _r(a["p99_ms"])
    cores = {k: _r(new[k.lower()]["cpu_cores"]) for k in "ABC"}
    return {
        "slo_now": bool(valid and p99 > SLO_P99_MS),
        "queue_growing": bool(a["queue_len"] > old["a"]["queue_len"]),
        "most_cores": max(cores, key=cores.get),
        "p99_level": None if not valid else int(np.searchsorted([5.0, 10.0, 20.0], p99, side="left")),
    }


def clef_prediction(name: str, answer: dict):
    """The model's answer in the same form as `clef_truth`, plus the probability it gave the truth form."""
    if answer is None:
        return None
    if answer["type"] == "noul":
        return answer["noul"] >= 0.5
    if answer["type"] == "choice":
        return answer["choice"]
    return int(max(answer["probabilities"], key=answer["probabilities"].get))


def clef_p_true(answer: dict, truth) -> float | None:
    """Probability the model gave to the true answer."""
    if answer is None or truth is None:
        return None
    if answer["type"] == "noul":
        return answer["noul"] if truth else 1.0 - answer["noul"]
    if answer["type"] == "choice":
        return answer["probabilities"][truth]
    return answer["probabilities"][str(truth)]
