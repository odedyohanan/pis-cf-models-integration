"""E2 building blocks: Clairic as a world model.

Clairic gets the recent telemetry (plain words) plus one candidate policy, and is asked for `estimate`
fields: four metrics at four horizons (0.5, 1.5, 5 and 10 s ahead). Estimates come from Clairic's typed head
in one shared pass (no tokens written; see results/e0), so 16 estimates cost little more than one.
We do not use the `forecast` field type: it expands into one estimate per step (20 steps x 4 metrics = 80
fields), which E0 showed is much longer to read.
"""
from __future__ import annotations

import numpy as np

from s1.render import render_diff, render_words

STEPS = (1, 3, 10, 20)  # windows ahead (0.5 s each)
TARGETS = {
    # metric: (description, unit, min, max, scale)
    "a_p99_ms": ("workload A's p99 latency", "ms", 0.5, 2000.0, "log"),
    "a_queue_len": ("the number of workload A requests waiting in the queue", "requests", 1.0, 20000.0, "log"),
    "b_rate": ("workload B's training rate", "batches/s", 0.0, 1200.0, "linear"),
    "c_work_core_ms": ("workload C's work per window", "core-ms", 0.0, 5000.0, "linear"),
}


def field_name(metric: str, step: int) -> str:
    return f"{metric}__{step}"


def forecast_fields(steps=STEPS) -> dict:
    """One `estimate` per metric and horizon."""
    out = {}
    for m, (desc, unit, lo, hi, scale) in TARGETS.items():
        for k in steps:
            out[field_name(m, k)] = {
                "type": "estimate", "min": lo, "max": hi, "scale": scale, "unit": unit,
                "instructions": f"Predict {desc} in the window {0.5 * k:g} s after the newest window, "
                                f"if the next policy below is applied and kept.",
            }
    return out


def clairic_state(state, candidate_idx: int | None) -> str:
    """Rendered history plus the next policy (None = the action-blind control: no policy is named)."""
    text = render_words(state.history, state.known)
    if candidate_idx is None:
        return text
    diff = render_diff(state.current, state.candidates[candidate_idx])
    change = "no change: the current policy stays" if diff == "no change" else diff
    return text + f"\nNext policy, applied now and kept for the next 10 s: {change}."


def parse_forecast(answers: dict, metric: str, steps=STEPS) -> dict[str, np.ndarray]:
    """median, p10, p90 per horizon (NaN where a field is missing)."""
    out = {k: np.full(len(steps), np.nan) for k in ("median", "p10", "p90")}
    for i, s in enumerate(steps):
        a = answers.get(field_name(metric, s)) or {}
        for k in out:
            if a.get(k) is not None:
                out[k][i] = float(a[k])
    return out
