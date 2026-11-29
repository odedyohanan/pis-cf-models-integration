"""Closed-loop runs on normal 60 s scenarios: a controller decides every window, the simulator runs it.

Controller protocol (the foundation's `pis.harness.Controller`):
    decide(tel, current, history) -> (policy, info)
`history` is newest last; older pairs are (telemetry, policy applied after it), the newest is (telemetry,
policy in force). `info` should carry `wall_s` (decision wall time) and, for model controllers, `model_calls`
and `input_tokens`.

    python -m s1.closed_loop   # R6 and Step A baselines -> results/raw/closed_loop
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import s1  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
BASE_CKPT = "models/rl_r6/final.pt"
CLOSED_LOOP_SEEDS = list(range(1150, 1160))
OUT = Path("results/raw/closed_loop")


class R6Controller:
    """R6 acting greedily (the foundation's base_r6 arm)."""

    def __init__(self, spec):
        from pis.runner import make_controller
        self.ctl = make_controller({"kind": "base", "checkpoint": BASE_CKPT}, spec)

    def decide(self, tel, current, history):
        t0 = time.perf_counter()
        policy, info = self.ctl.decide(tel, current, history)
        return policy, {**info, "wall_s": time.perf_counter() - t0}


class StepAController:
    """Phase A's Step A loop (ensemble of 5, configs/step_a.json), as the foundation's loop_a arm."""

    def __init__(self, spec):
        from pis.runner import make_controller
        cfg = json.loads((ROOT / "foundation/configs/step_a.json").read_text())
        self.ctl = make_controller({"kind": "loop", "members": list(cfg["members"]), "params": dict(cfg["params"]),
                                    "options": {}}, spec)

    def attach_sim(self, sim):
        self.ctl.attach_sim(sim)

    def decide(self, tel, current, history):
        t0 = time.perf_counter()
        policy, info = self.ctl.decide(tel, current, history)
        return policy, {**info, "wall_s": time.perf_counter() - t0}


def run_scenario(controller_factory, seed: int, duration_s: float = 60.0) -> dict:
    """One closed-loop episode; `controller_factory(spec)` builds the controller.

    Returns the foundation's `scenario_metrics` (value_per_s, slo_v2_pct, ...) plus seed, cpu_util_mean (mean
    over windows and CPUs), decide_p50_ms / decide_p95_ms (from info wall_s, else decide_ms), model_calls and
    input_tokens (sums of the info fields, 0 when absent) and wall_s (whole episode).
    """
    from pis.adapters import make_spec
    from pis.harness import run_scenario as run, scenario_metrics
    t0 = time.time()
    spec = make_spec(seed)
    recs = run(seed, controller_factory(spec), duration_s)
    ms = np.array([r["info"]["wall_s"] * 1000.0 if "wall_s" in r["info"] else r["info"].get("decide_ms", np.nan)
                   for r in recs], dtype=float)
    return {**scenario_metrics(recs, spec), "seed": seed,
            "cpu_util_mean": float(np.mean([np.mean(r["tel"]["cpu_util"]) for r in recs])),
            "decide_p50_ms": float(np.nanpercentile(ms, 50)), "decide_p95_ms": float(np.nanpercentile(ms, 95)),
            "model_calls": int(sum(r["info"].get("model_calls", 0) for r in recs)),
            "input_tokens": int(sum(r["info"].get("input_tokens", 0) for r in recs)),
            "wall_s": time.time() - t0}


def run_baselines(out: Path = OUT, seeds=CLOSED_LOOP_SEEDS) -> None:
    """R6 and Step A on the closed-loop seeds -> out/{r6,step_a}.json (lists of run_scenario results)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, factory in (("r6", R6Controller), ("step_a", StepAController)):
        rows = []
        for s in seeds:
            rows.append(run_scenario(factory, s))
            print(f"{name} seed {s}: value/s {rows[-1]['value_per_s']:.1f}, SLO v2 {rows[-1]['slo_v2_pct']:.2f} %, "
                  f"{rows[-1]['wall_s']:.0f} s", flush=True)
        (out / f"{name}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    run_baselines()
