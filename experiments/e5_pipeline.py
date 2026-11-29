"""E3/E5 closed loops on the same scenarios, deciding every 4 windows (2 s).

Arms (`--arm`):
  r6_every4          R6 alone at the same decision rate (CPU only; the fair control for the cadence)
  clef_every4        Clef alone picks among R6's candidates (E1's controller)
  clairic_rule       Clairic forecasts + the E3 tree rule ("expected"), no Clef        (E3 closed loop)
  clairic_clef       Clairic forecasts + Clef chooses                                   (E5 pipeline)
Output: results/raw/closed_loop/<arm>.json (one row per scenario; resumable per scenario).
`--summary` prints the comparison table (no simulation).
R6 and Step A deciding every window are in r6.json / step_a.json (from `python -m s1.closed_loop`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import s1  # noqa: E402,F401
from s1.closed_loop import CLOSED_LOOP_SEEDS, OUT, R6Controller, run_scenario  # noqa: E402

ARMS = ("r6_every4", "clef_every4", "clairic_rule", "clairic_clef")
EVERY = 4


def factory(arm: str):
    from s1.pipeline import EveryN, PipelineController
    if arm == "r6_every4":
        return lambda spec: EveryN(R6Controller(spec), EVERY)
    from s1.models import Clairic, Clef
    if arm == "clef_every4":
        from s1.clef_tasks import ClefController
        clef = Clef()
        return lambda spec: EveryN(ClefController(spec, clef=clef), EVERY)
    clairic = Clairic()
    if arm == "clairic_rule":
        return lambda spec: PipelineController(spec, clairic, mode="rule", every=EVERY)
    clef = Clef()
    return lambda spec: PipelineController(spec, clairic, clef=clef, mode="clef", every=EVERY)


def summary(seeds: list[int]) -> None:
    """Table over the given seeds, with each arm's difference to r6_every4 per seed (paired)."""
    rows = {}
    for arm in ("r6", "step_a") + ARMS:
        f = OUT / f"{arm}.json"
        if f.is_file():
            got = {r["seed"]: r for r in json.loads(f.read_text())}
            if all(s in got for s in seeds):
                rows[arm] = [got[s] for s in seeds]
    ctrl = rows.get("r6_every4")
    for arm, rs in rows.items():
        v = [r["value_per_s"] for r in rs]
        diff = [r["value_per_s"] - c["value_per_s"] for r, c in zip(rs, ctrl)] if ctrl else []
        print(f"{arm:13s} value/s mean {sum(v) / len(v):7.0f}  SLO v2 mean {sum(r['slo_v2_pct'] for r in rs) / len(rs):4.2f}%  "
              f"CPU util {sum(r['cpu_util_mean'] for r in rs) / len(rs):.2f}  vs r6_every4 per seed {[round(d) for d in diff]}  "
              f"calls {sum(r['model_calls'] for r in rs)}  tokens {sum(r['input_tokens'] for r in rs)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seeds", type=int, default=3, help="first N closed-loop seeds")
    ap.add_argument("--only", type=int, nargs="+", help="these closed-loop seeds instead of the first N")
    ap.add_argument("--summary", action="store_true", help="print the comparison table and exit")
    a = ap.parse_args()
    seeds = a.only or list(CLOSED_LOOP_SEEDS[: a.seeds])
    if a.only and not set(a.only) <= set(CLOSED_LOOP_SEEDS):
        ap.error(f"--only must be closed-loop seeds {CLOSED_LOOP_SEEDS[0]}-{CLOSED_LOOP_SEEDS[-1]}")
    if a.summary:
        summary(seeds)
        return
    if a.arm is None:
        ap.error("--arm is required (or use --summary)")
    out = OUT / f"{a.arm}.json"
    done = json.loads(out.read_text()) if out.is_file() else []
    have = {r["seed"] for r in done}
    make = factory(a.arm)
    for seed in seeds:
        if seed in have:
            continue
        t0 = time.time()
        r = run_scenario(make, seed)
        done.append(r)
        OUT.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(done, indent=1))
        print(f"{a.arm} seed {seed}: value/s {r['value_per_s']:.0f} SLO v2 {r['slo_v2_pct']:.1f}% "
              f"calls {r['model_calls']} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
