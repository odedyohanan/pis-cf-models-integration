"""E2: Clairic as a world model.

Parts:
  offline   ask Clairic for 16 estimates per (state, candidate) plus one action-blind call per state (cached)
  summary   metrics for the report -> results/raw/e2/summary.json
  analyze   compare with the simulator branches, the GRU and persistence -> results/raw/e2/analysis.json

States: a fixed subset of the state bank (default 60 normal + 40 degraded, chosen by a seeded rule that keeps
every "problem now" / pre-incident state first).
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
from s1.clairic_tasks import STEPS, TARGETS, clairic_state, forecast_fields, parse_forecast  # noqa: E402
from s1.models import Clairic  # noqa: E402
from s1.states import METRICS, gru_future, load_states  # noqa: E402

OUT = Path("results/raw/e2")


def subset(states, n_normal: int = 60, n_degraded: int = 40, seed: int = 0):
    """Interesting states first (problem now / incident soon), then a seeded random fill."""
    rng = np.random.default_rng(seed)
    out = []
    for kind, n in (("normal", n_normal), ("degraded", n_degraded)):
        pool = [s for s in states if s.kind == kind]
        hot = [s for s in pool if s.problem_now or s.onset_within_h]
        cold = [s for s in pool if not (s.problem_now or s.onset_within_h)]
        hot = [hot[i] for i in rng.permutation(len(hot))][: n // 2]
        cold = [cold[i] for i in rng.permutation(len(cold))][: n - len(hot)]
        out += sorted(hot + cold, key=lambda s: s.sid)
    return out


def part_offline(args) -> None:
    states = subset(load_states(), args.normal, args.degraded)
    model = Clairic()
    fields = forecast_fields()
    t0 = time.time()
    for i, s in enumerate(states):
        for k in [None] + list(range(len(s.candidates))):
            model.extract(clairic_state(s, k), fields)
        print(f"[{i + 1}/{len(states)}] {s.sid} {time.time() - t0:.0f}s rested {model.throttle.rested_s:.0f}s",
              flush=True)


def _truth(s, k: int, metric: str) -> np.ndarray:
    """Branch samples (B, len(STEPS)) for a metric."""
    return s.branch[k][:, [st - 1 for st in STEPS], METRICS.index(metric)]


def _spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.ptp(a) == 0 or np.ptp(b) == 0 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def part_analyze(args) -> None:
    states = subset(load_states(), args.normal, args.degraded)
    model = Clairic(backend=_never)
    fields = forecast_fields()
    rows = []
    for s in states:
        blind = model.cached(model.request(clairic_state(s, None), fields))
        last = s.history[-1][0]
        persist = {"a_p99_ms": last["a"]["p99_ms"], "a_queue_len": last["a"]["queue_len"],
                   "b_rate": last["b"]["rate"], "c_work_core_ms": last["c"]["work_core_ms"]}
        for k in range(len(s.candidates)):
            r = model.cached(model.request(clairic_state(s, k), fields))
            if r is None:
                continue
            gru = gru_future(s, k, max(STEPS)) if s.kind == "normal" else None
            row = {"sid": s.sid, "kind": s.kind, "cand": k, "source": s.cand_source[k],
                   "wall_s": r["_meta"]["wall_s"], "tokens": r["_meta"]["usage"].get("input_tokens"),
                   "passes": r["_meta"]["usage"].get("passes"), "error": r["_meta"]["error"]}
            for m in TARGETS:
                p = parse_forecast(r["answers"], m)
                pb = parse_forecast(blind["answers"], m) if blind else None
                tr = _truth(s, k, m)
                row[m] = {"median": p["median"].tolist(), "p10": p["p10"].tolist(), "p90": p["p90"].tolist(),
                          "blind_median": pb["median"].tolist() if pb else None,
                          "truth_mean": tr.mean(axis=0).tolist(), "truth_samples": tr.tolist(),
                          "persist": float(persist[m]),
                          "gru": [float(gru[m][st - 1]) for st in STEPS] if gru is not None else None}
            rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(rows))
    print(f"{len(rows)} (state, candidate) rows")


def _err(pred, truth, metric: str) -> np.ndarray:
    """Absolute error; for log-scale metrics in log10 units (0.3 = a factor of 2)."""
    lo, scale = TARGETS[metric][2], TARGETS[metric][4]
    pred, truth = np.asarray(pred, float), np.asarray(truth, float)
    if scale == "log":
        pred, truth = np.log10(np.maximum(pred, lo)), np.log10(np.maximum(truth, lo))
    return np.abs(pred - truth)


def part_summary(_args) -> None:
    """Numbers for the E2 report (reads analysis.json only)  -> results/raw/e2/summary.json"""
    from s1.metrics import bootstrap_ci, would_be_cost
    rows = [r for r in json.loads((OUT / "analysis.json").read_text()) if not r["error"]]
    out: dict = {"rows": len(rows), "states": len({r["sid"] for r in rows}), "steps": list(STEPS), "metrics": {}}
    for m in TARGETS:
        res = {}
        for kind in ("normal", "degraded", "all"):
            sub = [r for r in rows if kind == "all" or r["kind"] == kind]
            if not sub:
                continue
            d = {"n": len(sub), "by_step": []}
            for i, st in enumerate(STEPS):
                truth = [r[m]["truth_mean"][i] for r in sub]
                e = {"step": st}
                preds = {"clairic": [r[m]["median"][i] for r in sub], "persist": [r[m]["persist"] for r in sub]}
                if all(r[m]["blind_median"] is not None for r in sub):
                    preds["clairic_blind"] = [r[m]["blind_median"][i] for r in sub]
                if all(r[m]["gru"] is not None for r in sub):
                    preds["gru"] = [r[m]["gru"][i] for r in sub]
                for name, pr in preds.items():
                    err = _err(pr, truth, m)
                    ok = np.isfinite(err)
                    mean, lo, hi = bootstrap_ci(err[ok])
                    e[name] = {"mae": mean, "lo": lo, "hi": hi, "missing": int((~ok).sum())}
                samples = [(r[m]["p10"][i], r[m]["p90"][i], r[m]["truth_samples"]) for r in sub]
                inside = [np.mean([(a <= x[i] <= b) for x in ts]) for a, b, ts in samples if a == a and b == b]
                e["coverage_p10_p90"] = float(np.mean(inside)) if inside else float("nan")
                d["by_step"].append(e)
            # does the forecast follow the action? per state, rank the candidates at 1.5 s
            corr, spread_model, spread_truth = [], [], []
            for sid in sorted({r["sid"] for r in sub}):
                rs = [r for r in sub if r["sid"] == sid]
                if len(rs) < 3:
                    continue
                t = np.array([r[m]["truth_mean"][1] for r in rs])
                p = np.array([r[m]["median"][1] for r in rs])
                spread_truth.append(float(np.ptp(_err(t, np.full(len(t), t.min()), m))))
                spread_model.append(float(np.ptp(_err(p, np.full(len(p), np.nanmin(p)), m))) if np.isfinite(p).all()
                                    else np.nan)
                c = _spearman(p, t)
                if c == c:
                    corr.append(c)
            d["action_rank_corr_step3"] = {"mean": float(np.mean(corr)) if corr else float("nan"),
                                           "states": len(corr)}
            d["candidate_spread_step3"] = {"truth": float(np.nanmean(spread_truth)) if spread_truth else None,
                                           "clairic": float(np.nanmean(spread_model)) if spread_model else None}
            res[kind] = d
        out["metrics"][m] = res
    secs = np.array([r["wall_s"] for r in rows])
    toks = np.array([r["tokens"] for r in rows], float)
    out["latency"] = {"call_p50_s": float(np.median(secs)), "call_p95_s": float(np.percentile(secs, 95)),
                      "tokens_mean": float(toks.mean()), "passes_mean": float(np.mean([r["passes"] or 1 for r in rows])),
                      "would_be_cost_all_usd_promo": would_be_cost(int(toks.sum()), 0.10),
                      "would_be_cost_all_usd_list": would_be_cost(int(toks.sum()), 0.24),
                      "would_be_cost_per_call_usd_list": would_be_cost(int(toks.mean()), 0.24)}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def _never(request):
    raise RuntimeError("cache-only")


PARTS = {"offline": part_offline, "analyze": part_analyze, "summary": part_summary}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=PARTS)
    ap.add_argument("--normal", type=int, default=60)
    ap.add_argument("--degraded", type=int, default=40)
    a = ap.parse_args()
    PARTS[a.part](a)
