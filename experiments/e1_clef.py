"""E1: Clef as a decision and state-evaluation model.

Parts:
  offline   ask Clef about every state of the state bank (cached, resumable)   -> answers in the cache
  analyze   join answers with the truth and baselines                         -> results/raw/e1/offline.json
  loop      Clef chooses the policy every window on the closed-loop scenarios -> results/raw/closed_loop/clef.json

Per state, up to three Clef calls (one model, one process; the GPU throttle applies):
  1. current state      -> trouble questions (E1a), "trouble in 1.5 s?" (E1b, no help), best policy (E1c)
  2. state + GRU forecast of the next 1.5 s with the current policy kept -> "trouble in 1.5 s?" (normal states)
  3. state + the true future (mean of the simulator branches) -> same question (upper bound)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import s1  # noqa: E402,F401
from s1.clef_tasks import (action_question, branch_mean, choice_probabilities, chosen_index,  # noqa: E402
                           expected_score, future_text, noul, step_a_choice, trouble_at, trouble_questions)
from s1.models import Clef  # noqa: E402
from s1.render import render_words  # noqa: E402
from s1.states import gru_future, load_states  # noqa: E402

OUT = Path("results/raw/e1")
STEP = 3  # 1.5 s ahead, the decision horizon of Step A
FUTURE_Q = {"trouble_future": {"type": "noul", "instructions": "Will workload A break its 10 ms p99 SLO 1.5 s "
                                                               "from now?"}}


def _seed(sid: str) -> int:
    return int.from_bytes(sid.encode()[-4:].rjust(4, b"0"), "little")


def requests(state) -> dict[str, tuple[str, dict, dict]]:
    """name -> (state text, questions, option ids) for one state."""
    text = render_words(state.history, state.known)
    act, ids = action_question(state.current, state.candidates, seed=_seed(state.sid))
    out = {"main": (text, {**trouble_questions(), **FUTURE_Q, **act}, ids)}
    keep = len(state.candidates) - 1
    if state.kind == "normal":
        g = gru_future(state, keep, STEP)
        out["gru"] = (text + "\n" + future_text(g, STEP, "A learned model predicts"), FUTURE_Q, {})
    out["true"] = (text + "\n" + future_text(branch_mean(state, keep), STEP, "Measured"), FUTURE_Q, {})
    return out


def part_offline(args) -> None:
    states = load_states()[: args.limit]
    clef = Clef()
    t0 = time.time()
    for i, s in enumerate(states):
        for text, qs, _ in requests(s).values():
            clef.ask(text, qs)
        print(f"[{i + 1}/{len(states)}] {s.sid} {time.time() - t0:.0f}s rested {clef.throttle.rested_s:.0f}s",
              flush=True)


def part_analyze(args) -> None:
    states = load_states()[: args.limit]
    clef = Clef(backend=_never)
    rows = []
    for s in states:
        req = requests(s)
        got = {k: clef.cached(clef.request(t, q)) for k, (t, q, _) in req.items()}
        if got["main"] is None:
            continue
        a = got["main"]["answers"]
        ids = req["main"][2]
        last, first = s.history[-1][0]["a"], s.history[0][0]["a"]
        keep = len(s.candidates) - 1
        row = {
            "sid": s.sid, "kind": s.kind, "split": s.split,
            "problem_now": s.problem_now, "onset_within_h": s.onset_within_h,
            "trouble_future_truth": trouble_at(s, keep, STEP),
            "p_trouble_now": noul(a.get("trouble_now")), "p_incident_soon": noul(a.get("incident_soon")),
            "severity": expected_score(a.get("severity")),
            "at_risk": (a.get("at_risk") or {}).get("choice"),
            "p_future_plain": noul(a.get("trouble_future")),
            "p_future_gru": noul(got["gru"]["answers"].get("trouble_future")) if got.get("gru") else None,
            "p_future_true": noul(got["true"]["answers"].get("trouble_future")) if got.get("true") else None,
            "rule_p99": float(last["p99_ms"]), "rule_queue_growth": float(last["queue_len"] - first["queue_len"]),
            "clef_choice": chosen_index(a.get("best_policy"), ids),
            "clef_probs": choice_probabilities(a.get("best_policy"), ids).tolist(),
            "scores": s.scores.tolist(), "best": s.best, "cand_source": s.cand_source,
            "slo_by_cand": [float(x) for x in s.branch[:, :, :STEP, :][..., _metric("a_slo_v2")].mean(axis=(1, 2))],
            "value_by_cand": [float(x) for x in s.branch[:, :, :STEP, :][..., _metric("value_s")].mean(axis=(1, 2))],
            "clef_s": got["main"]["_meta"]["wall_s"],
            "clef_tokens": got["main"]["_meta"]["usage"].get("input_tokens"),
        }
        if s.kind == "normal":
            row["step_a_choice"] = step_a_choice(s)
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "offline.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} states analysed")


def _metric(name: str) -> int:
    from s1.states import METRICS
    return METRICS.index(name)


def _never(request):
    raise RuntimeError("cache-only")


def part_loop(args) -> None:
    from s1.closed_loop import CLOSED_LOOP_SEEDS, OUT as LOOP_OUT, run_scenario
    from s1.clef_tasks import ClefController
    clef = Clef()
    seeds = CLOSED_LOOP_SEEDS[: args.limit]
    out = LOOP_OUT / "clef.json"
    done = json.loads(out.read_text()) if out.is_file() else []
    have = {r["seed"] for r in done}
    for seed in seeds:
        if seed in have:
            continue
        t0 = time.time()
        r = run_scenario(lambda spec: ClefController(spec, clef=clef), seed)
        done.append(r)
        LOOP_OUT.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(done, indent=1))
        print(f"seed {seed}: value/s {r['value_per_s']:.0f} SLO v2 {r['slo_v2_pct']:.1f}% "
              f"{time.time() - t0:.0f}s", flush=True)


PARTS = {"offline": part_offline, "analyze": part_analyze, "loop": part_loop}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=PARTS)
    ap.add_argument("--limit", type=int, default=None)
    PARTS[ap.parse_args().part](ap.parse_args())
