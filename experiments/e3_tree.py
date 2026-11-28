"""E3: choose among candidates with a depth-1 tree of Clairic's scenarios (offline, on E2's answers).

Needs `experiments/e2_world_model.py offline` first (it reads E2's cached answers; no new model calls).
Compares, on the same states and candidates, against the truth (simulator branches): the tree with three
rules, R6's own pick, keep-current, Step A (GRU ensemble), Clef's E1 choice, random and the oracle.
Output: results/raw/e3/offline.json and a printed table.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import s1  # noqa: E402,F401
from s1.clairic_tasks import TARGETS, clairic_state, forecast_fields, parse_forecast  # noqa: E402
from s1.clef_tasks import step_a_choice  # noqa: E402
from s1.metrics import bootstrap_ci, regret, top1  # noqa: E402
from s1.models import Clairic  # noqa: E402
from s1.states import load_states, spec_of, step_a_params  # noqa: E402
from s1.tree import candidate_value, choose, scenarios, score_scenarios  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2_world_model import subset  # noqa: E402

OUT = Path("results/raw/e3")
RULES = ("expected", "worst", "median")


def main() -> None:
    model = Clairic(backend=lambda r: (_ for _ in ()).throw(RuntimeError("cache-only")))
    e1 = Path("results/raw/e1/offline.json")
    clef_choice = {r["sid"]: r["clef_choice"] for r in json.loads(e1.read_text())} if e1.is_file() else {}
    p = step_a_params()
    rows = []
    for s in subset(load_states()):
        if s.kind != "normal":
            continue  # decisions are compared on normal states, where Step A's GRU is a fair baseline
        preds = []
        for k in range(len(s.candidates)):
            r = model.cached(model.request(clairic_state(s, k), forecast_fields()))
            preds.append(None if r is None else {m: {q: v.tolist() for q, v in parse_forecast(r["answers"], m).items()}
                                                 for m in TARGETS})
        if any(x is None for x in preds):
            continue
        spec = spec_of(s)
        picks = {}
        for rule in RULES:
            vals = np.array([candidate_value(score_scenarios(spec, scenarios(x, s.known), p), rule) for x in preds])
            picks[f"tree_{rule}"] = choose(vals)
        picks["r6"] = 0
        picks["keep_current"] = len(s.candidates) - 1
        picks["step_a"] = step_a_choice(s)
        if clef_choice.get(s.sid) is not None:
            picks["clef_e1"] = clef_choice[s.sid]
        row = {"sid": s.sid, "picks": picks,
               "regret": {k: regret(v, s) for k, v in picks.items()},
               "top1": {k: bool(top1(v, s)) for k, v in picks.items()},
               "regret_random": float(np.mean([regret(k, s) for k in range(len(s.candidates))])),
               "spread": float(s.scores.max() - s.scores.min())}
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "offline.json").write_text(json.dumps(rows, indent=1))
    names = sorted({k for r in rows for k in r["picks"]})
    print(f"{len(rows)} normal states")
    for k in names + ["random"]:
        reg = [r["regret_random"] if k == "random" else r["regret"][k] for r in rows if k == "random" or k in r["regret"]]
        t1 = [r["top1"][k] for r in rows if k in r["top1"]]
        m, lo, hi = bootstrap_ci(reg)
        print(f"{k:14s} regret {m:6.2f} [{lo:5.2f}, {hi:5.2f}]  top-1 {np.mean(t1) if t1 else float('nan'):.2f}")


if __name__ == "__main__":
    main()
