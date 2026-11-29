"""E4: features for small classical models, from raw telemetry and from the System One models.

- `raw_features`: numbers straight from the newest window plus changes over the last 4 windows.
- `clairic_fields`: what Clairic is asked per state (three estimates and one short enum).
- `model_features`: Clairic's answers plus Clef's answers from E1 (probabilities and expected severity).
Missing answers become NaN; the models below handle NaN (trees) or impute (logistic regression).
"""
from __future__ import annotations

import numpy as np

RAW_NAMES = ["p99_ms", "queue_len", "queue_overdue", "late_new", "a_rate", "a_cores", "b_rate", "c_work",
             "gpu_temp_max", "d4_p99_ms", "d4_queue_len", "d4_a_rate", "d4_b_rate"]
CLAIRIC_NAMES = ["cl_p99_10s", "cl_queue_10s", "cl_risk", "cl_trend_up", "cl_trend_down"]
CLEF_NAMES = ["clef_trouble_now", "clef_incident_soon", "clef_severity", "clef_future_1_5s"]
FEATURE_NAMES = {"raw": RAW_NAMES, "model": CLAIRIC_NAMES + CLEF_NAMES,
                 "both": RAW_NAMES + CLAIRIC_NAMES + CLEF_NAMES}


def raw_features(history: list[tuple[dict, dict]]) -> np.ndarray:
    new, old = history[-1][0], history[-5][0] if len(history) >= 5 else history[0][0]
    a, b = new["a"], new["b"]
    return np.array([a["p99_ms"], a["queue_len"], a["queue_overdue"], a["late_new"], a["rate"], a["cpu_cores"],
                     b["rate"], new["c"]["work_core_ms"], max(new["gpu_temp"]),
                     a["p99_ms"] - old["a"]["p99_ms"], a["queue_len"] - old["a"]["queue_len"],
                     a["rate"] - old["a"]["rate"], b["rate"] - old["b"]["rate"]], dtype=float)


def clairic_fields() -> dict:
    return {
        "p99_10s": {"type": "estimate", "min": 0.5, "max": 2000.0, "scale": "log", "unit": "ms",
                    "instructions": "Predict workload A's p99 latency 10 s after the newest window if nothing changes."},
        "queue_10s": {"type": "estimate", "min": 1.0, "max": 20000.0, "scale": "log", "unit": "requests",
                      "instructions": "Predict the number of workload A requests waiting 10 s after the newest "
                                      "window if nothing changes."},
        "risk": {"type": "estimate", "min": 0.0, "max": 1.0,
                 "instructions": "Probability that workload A breaks its 10 ms p99 SLO in most windows of the next "
                                 "10 s if nothing changes."},
        "trend": {"type": "enum", "enum": ["rising", "flat", "falling"],
                  "instructions": "Direction of workload A's latency and queue over the shown windows."},
    }


def _median(a: dict | None) -> float:
    return float(a["median"]) if a and a.get("median") is not None else np.nan


def model_features(clairic_answers: dict | None, clef_row: dict | None) -> np.ndarray:
    ca = clairic_answers or {}
    trend = (ca.get("trend") or {}).get("value")
    cr = clef_row or {}
    return np.array([_median(ca.get("p99_10s")), _median(ca.get("queue_10s")), _median(ca.get("risk")),
                     np.nan if trend is None else float(trend == "rising"),
                     np.nan if trend is None else float(trend == "falling"),
                     cr.get("p_trouble_now", np.nan), cr.get("p_incident_soon", np.nan),
                     cr.get("severity", np.nan), cr.get("p_future_plain", np.nan)], dtype=float)
