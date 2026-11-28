"""E0: can Clef and Clairic read our telemetry, and how does their inference behave?

Parts (run one at a time):
  states    build the probe states (R6 on development seeds)            -> results/raw/e0/states.json
  accuracy  known-answer questions/fields, both renderers, both models  -> results/raw/e0/accuracy.json
  anatomy   latency vs state length / options / questions / field types -> results/raw/e0/anatomy.json
  timing    20 uncached calls per model (run once normally, once with gentle.sh) -> timing_<label>.json
  summary   print the tables used in results/e0/report.md

Model answers are cached (results/raw/cache), so `accuracy` can be stopped and resumed. `anatomy` and
`timing` use throw-away caches on purpose: they measure real calls.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import s1  # noqa: E402,F401
from s1.cache import Cache  # noqa: E402
from s1.models import Clairic, Clef, local_backend, peak_memory_gb  # noqa: E402
from s1.probe import (clairic_readback_fields, clef_known_questions, clef_p_true, clef_prediction,  # noqa: E402
                      clef_truth, probe_states, readback_correct, readback_truth)
from s1.render import RENDERERS  # noqa: E402

OUT = Path("results/raw/e0")


def _save(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=1, default=str))


def _load_states() -> list[dict]:
    states = json.loads((OUT / "states.json").read_text())
    for s in states:
        s["history"] = [tuple(p) for p in s["history"]]
    return states


def part_states(_args) -> None:
    states = probe_states()
    _save("states.json", states)
    kinds = [s["kind"] for s in states]
    print(f"{len(states)} states: {kinds.count('normal')} normal, {kinds.count('degraded')} degraded")


def part_accuracy(args) -> None:
    states = _load_states()[: args.limit]
    clef, clairic = Clef(), Clairic()
    rows = []
    t0 = time.time()
    for i, s in enumerate(states):
        for rname, render in RENDERERS.items():
            text = render(s["history"], s["known"])
            ca = clef.ask(text, clef_known_questions())
            xa = clairic.extract(text, clairic_readback_fields())
            ct, xt = clef_truth(s["history"]), readback_truth(s["history"])
            row = {"sid": s["sid"], "kind": s["kind"], "renderer": rname, "chars": len(text),
                   "clef_s": ca["_meta"]["wall_s"], "clairic_s": xa["_meta"]["wall_s"],
                   "clef_tokens": ca["_meta"]["usage"].get("input_tokens"),
                   "clairic_tokens": xa["_meta"]["usage"].get("input_tokens"),
                   "clairic_passes": xa["_meta"]["usage"].get("passes"),
                   "errors": [e for e in (ca["_meta"]["error"], xa["_meta"]["error"]) if e]}
            for q in clef_known_questions():
                ans = ca["answers"].get(q)
                row[f"clef.{q}.truth"] = ct[q]
                row[f"clef.{q}.pred"] = clef_prediction(q, ans)
                row[f"clef.{q}.p_true"] = clef_p_true(ans, ct[q])
            for f in clairic_readback_fields():
                ans = xa["answers"].get(f) or {}
                row[f"clairic.{f}.truth"] = xt[f]
                row[f"clairic.{f}.value"] = ans.get("value")
                row[f"clairic.{f}.ok"] = readback_correct(f, ans.get("value"), xt[f])
                row[f"clairic.{f}.confidence"] = ans.get("confidence")
            rows.append(row)
        print(f"[{i + 1}/{len(states)}] {s['sid']} {time.time() - t0:.0f}s", flush=True)
    _save("accuracy.json", rows)
    _save("accuracy_examples.json", {"state": states[0]["sid"],
                                     "json_text": RENDERERS["json"](states[0]["history"], states[0]["known"]),
                                     "words_text": RENDERERS["words"](states[0]["history"], states[0]["known"])})
    print("peak memory GB", round(peak_memory_gb(), 2))


def _median_time(fn, repeats: int) -> float:
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def part_anatomy(args) -> None:
    states = _load_states()
    clef_b, clairic_b = local_backend("clef-flash-4bit"), local_backend("clairic-flash-4bit")
    tmp = Path(tempfile.mkdtemp())
    res: dict = {"clef": {}, "clairic": {}}
    render = RENDERERS["json"]

    def clef_call(text, questions):
        return lambda: Clef(cache=Cache(tmp / str(time.perf_counter_ns())), backend=clef_b).ask(text, questions)

    def clairic_call(text, fields):
        return lambda: Clairic(cache=Cache(tmp / str(time.perf_counter_ns())), backend=clairic_b).extract(text, fields)

    s = states[0]
    full = render(s["history"], s["known"])
    clef_call(full, {"q": {"type": "noul"}})()  # warm-up (first shapes compile kernels)
    clairic_call(full, {"x": {"type": "number"}})()
    for n in (1, 4, 8):
        text = render(s["history"][-n:], s["known"])
        res["clef"][f"windows={n}"] = {"chars": len(text), "s": _median_time(
            clef_call(text, {"q": {"type": "noul", "instructions": "Is A's p99 above 10 ms?"}}), args.repeats)}
        res["clairic"][f"windows={n}, 1 number"] = {"chars": len(text), "s": _median_time(
            clairic_call(text, {"x": {"type": "number", "instructions": "A's queue length in the newest window"}}),
            args.repeats)}
    for k in (2, 5, 10, 20):
        q = {"q": {"type": "choice", "instructions": "Which option fits the newest window best?",
                   "criteria": {f"opt{i}": f"option number {i}" for i in range(k)}}}
        res["clef"][f"1 choice, {k} options"] = {"s": _median_time(clef_call(full, q), args.repeats)}
    for n in (1, 8, 32):
        qs = {f"q{i}": {"type": "noul", "instructions": f"Is CPU {i % 8} busier than {10 * (i // 8 + 1)} %?"}
              for i in range(n)}
        res["clef"][f"{n} noul questions"] = {"s": _median_time(clef_call(full, qs), args.repeats)}
    number = {"type": "number", "instructions": "A's queue length in the newest window"}
    est = {"type": "estimate", "min": 0, "max": 1000, "instructions": "A's p99 latency in ms 10 s later"}
    cases = {
        "1 number": {"x": number},
        "5 numbers": {f"x{i}": {**number, "instructions": f"value {i}: " + number["instructions"]} for i in range(5)},
        "1 text": {"t": {"type": "text", "instructions": "Describe the trend of A's latency in a few words."}},
        "1 estimate": {"e": est},
        "5 estimates": {f"e{i}": {**est, "instructions": f"A's p99 latency in ms {2 * (i + 1)} s later"}
                        for i in range(5)},
        "1 forecast, horizon 20": {"f": {"type": "forecast", "min": 0, "max": 1000, "horizon": 20,
                                         "interval": "step", "instructions": "A's p99 latency in ms per window"}},
    }
    for name, fields in cases.items():
        r = clairic_call(full, fields)()
        res["clairic"][name] = {"s": _median_time(clairic_call(full, fields), args.repeats),
                                "passes": r["_meta"]["usage"].get("passes"),
                                "input_tokens": r["_meta"]["usage"].get("input_tokens"),
                                "output_tokens": r["_meta"]["usage"].get("output_tokens")}
    res["peak_memory_gb"] = round(peak_memory_gb(), 2)
    _save("anatomy.json", res)
    print(json.dumps(res, indent=1))


def _therm() -> str:
    try:
        return subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # not essential
        return f"unavailable: {e}"


def part_timing(args) -> None:
    states = _load_states()[:20]
    tmp = Path(tempfile.mkdtemp())
    out = {"label": args.label, "therm_before": _therm()}
    for name, cls, payload in (("clef", Clef, clef_known_questions()), ("clairic", Clairic, clairic_readback_fields())):
        backend = local_backend(f"{name}-flash-4bit")
        model = cls(cache=Cache(tmp / name), backend=backend)
        call = model.ask if name == "clef" else model.extract
        call(RENDERERS["json"](states[0]["history"], states[0]["known"]) + " ", payload)  # warm-up
        times = []
        for s in states:
            r = call(RENDERERS["json"](s["history"], s["known"]), payload)
            times.append(r["_meta"]["wall_s"])
        out[name] = {"median_s": statistics.median(times), "max_s": max(times), "n": len(times)}
    out["therm_after"] = _therm()
    _save(f"timing_{args.label}.json", out)
    print(json.dumps(out, indent=1))


def part_summary(_args) -> None:
    rows = json.loads((OUT / "accuracy.json").read_text())
    for rname in RENDERERS:
        rs = [r for r in rows if r["renderer"] == rname]
        print(f"\n## renderer {rname}: {len(rs)} states, mean chars {statistics.mean(r['chars'] for r in rs):.0f}, "
              f"Clef tokens {statistics.mean(r['clef_tokens'] or 0 for r in rs):.0f}, "
              f"Clairic tokens {statistics.mean(r['clairic_tokens'] or 0 for r in rs):.0f}")
        print(f"median time: Clef {statistics.median(r['clef_s'] for r in rs):.2f} s, "
              f"Clairic {statistics.median(r['clairic_s'] for r in rs):.2f} s; errors "
              f"{sum(len(r['errors']) for r in rs)}")
        for q in clef_known_questions():
            ok = [r[f"clef.{q}.pred"] == r[f"clef.{q}.truth"] for r in rs if r[f"clef.{q}.truth"] is not None]
            pt = [r[f"clef.{q}.p_true"] for r in rs if r[f"clef.{q}.p_true"] is not None]
            truths = [r[f"clef.{q}.truth"] for r in rs if r[f"clef.{q}.truth"] is not None]
            base = max(truths.count(v) for v in set(map(str, truths)) | set(truths)) / len(truths) if truths else 0
            print(f"Clef {q:14s} accuracy {sum(ok)}/{len(ok)}  mean p(true answer) {statistics.mean(pt):.2f}  "
                  f"(always-majority baseline {base:.2f})")
        for f in clairic_readback_fields():
            ok = [r[f"clairic.{f}.ok"] for r in rs if r[f"clairic.{f}.ok"] is not None]
            print(f"Clairic {f:12s} correct {sum(ok)}/{len(ok)}")


PARTS = {"states": part_states, "accuracy": part_accuracy, "anatomy": part_anatomy,
         "timing": part_timing, "summary": part_summary}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=PARTS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--label", default="normal")
    args = ap.parse_args()
    PARTS[args.part](args)
