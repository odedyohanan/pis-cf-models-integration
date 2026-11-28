"""E1: Clef as a decision and state-evaluation model.

Parts:
  offline   ask Clef about every state of the state bank (cached, resumable)   -> answers in the cache
  analyze   join answers with the truth and baselines                         -> results/raw/e1/offline.json
  summary   metrics for the report                                     -> results/raw/e1/summary.json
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
from collections import Counter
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


def _auc_ci(score, y, n: int = 1000) -> tuple[float, float, float]:
    from s1.metrics import roc_auc
    score, y = np.asarray(score, float), np.asarray(y, bool)
    rng = np.random.default_rng(0)
    boots = [roc_auc(score[i], y[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    boots = [b for b in boots if b == b]
    return roc_auc(score, y), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def part_summary(_args) -> None:
    """Numbers for the E1 report (reads offline.json only)  -> results/raw/e1/summary.json"""
    from s1.metrics import bootstrap_ci, brier, recall_at_fa, would_be_cost
    rows = json.loads((OUT / "offline.json").read_text())
    out: dict = {"n": len(rows)}

    def detect(name, sub, target, scores):
        y = np.array([r[target] for r in sub], bool)
        res = {"n": len(sub), "positives": int(y.sum()), "scores": {}}
        for sname, f in scores.items():
            x = np.array([f(r) for r in sub], float)
            auc, lo, hi = _auc_ci(x, y)
            d = {"auc": auc, "auc_lo": lo, "auc_hi": hi, "recall_at_fa10": recall_at_fa(x, y, 0.1)}
            if sname.startswith("clef"):
                d["brier"] = brier(x, y)
                d["brier_base_rate"] = brier(np.full(len(y), y.mean()), y)
            res["scores"][sname] = d
        out[name] = res

    rules = {"rule_p99": lambda r: r["rule_p99"], "rule_queue_growth": lambda r: r["rule_queue_growth"]}
    detect("e1a_trouble_now", rows, "problem_now",
           {"clef_p_trouble_now": lambda r: r["p_trouble_now"], "clef_severity": lambda r: r["severity"], **rules})
    calm = [r for r in rows if not r["problem_now"]]
    detect("e1a_incident_soon_calm", calm, "onset_within_h",
           {"clef_p_incident_soon": lambda r: r["p_incident_soon"], "clef_severity": lambda r: r["severity"], **rules})
    normal = [r for r in rows if r["kind"] == "normal"]
    detect("e1b_future_normal", normal, "trouble_future_truth",
           {"clef_plain": lambda r: r["p_future_plain"], "clef_with_gru": lambda r: r["p_future_gru"],
            "clef_with_true": lambda r: r["p_future_true"], **rules})
    detect("e1b_future_all", rows, "trouble_future_truth",
           {"clef_plain": lambda r: r["p_future_plain"], "clef_with_true": lambda r: r["p_future_true"], **rules})

    def choose(kind):
        sub = [r for r in rows if r["kind"] == kind and r["clef_choice"] is not None]
        pickers = {"clef": lambda r: r["clef_choice"], "r6": lambda r: 0,
                   "keep_current": lambda r: len(r["scores"]) - 1, "oracle": lambda r: r["best"]}
        if kind == "normal":
            pickers["step_a"] = lambda r: r["step_a_choice"]
        res = {"n": len(sub), "pickers": {}}
        for name, f in {**pickers, "random": None}.items():
            if f is None:
                reg = [float(np.mean([max(r["scores"]) - x for x in r["scores"]])) for r in sub]
                t1 = [float(np.mean([x >= max(r["scores"]) for x in r["scores"]])) for r in sub]
            else:
                reg = [max(r["scores"]) - r["scores"][f(r)] for r in sub]
                t1 = [r["scores"][f(r)] >= max(r["scores"]) for r in sub]
            m, lo, hi = bootstrap_ci(reg)
            res["pickers"][name] = {"regret": m, "regret_lo": lo, "regret_hi": hi, "top1": float(np.mean(t1))}
        res["clef_pick_counts"] = dict(Counter(r["cand_source"][r["clef_choice"]] for r in sub))
        res["same_as_keep_share"] = float(np.mean([r["scores"][0] == r["scores"][-1] for r in sub]))
        res["clef_max_prob_mean"] = float(np.mean([max(r["clef_probs"]) for r in sub]))
        return res

    out["e1c_normal"], out["e1c_degraded"] = choose("normal"), choose("degraded")
    secs = np.array([r["clef_s"] for r in rows])
    toks = np.array([r["clef_tokens"] for r in rows])
    out["latency"] = {"main_call_p50_s": float(np.median(secs)), "main_call_p95_s": float(np.percentile(secs, 95)),
                      "tokens_mean": float(toks.mean()), "tokens_p95": float(np.percentile(toks, 95)),
                      "would_be_cost_main_calls_usd": would_be_cost(int(toks.sum())),
                      "would_be_cost_per_decision_usd": would_be_cost(int(toks.mean()))}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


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


PARTS = {"offline": part_offline, "analyze": part_analyze, "summary": part_summary, "loop": part_loop}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=PARTS)
    ap.add_argument("--limit", type=int, default=None)
    PARTS[ap.parse_args().part](ap.parse_args())
