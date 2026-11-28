"""E0: can Clef and Clairic read our telemetry, and how does their inference behave?

Parts (run one at a time):
  states    build the probe states (R6 on development seeds)            -> results/raw/e0/states.json
  accuracy  known-answer questions/fields, both renderers, one --model per run (answers are cached)
  rows      join cached answers with the truth                          -> results/raw/e0/accuracy.json
  anatomy   latency vs state length / options / questions / field types, one --model -> anatomy_<model>.json
  summary   print the tables used in results/e0/report.md

Model answers are cached (results/raw/cache), so `accuracy` can be stopped and resumed. `anatomy` and
`timing` use throw-away caches on purpose: they measure real calls.
"""
from __future__ import annotations

import argparse
import json
import statistics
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


def _requests(states: list[dict]):
    """(state, renderer name, rendered text) for every probe."""
    for s in states:
        for rname, render in RENDERERS.items():
            yield s, rname, render(s["history"], s["known"])


def part_accuracy(args) -> None:
    """Ask one model (`--model`) every probe question. One model per process keeps memory low."""
    states = _load_states()[: args.limit]
    model = Clef() if args.model == "clef" else Clairic()
    t0 = time.time()
    for i, (s, rname, text) in enumerate(_requests(states)):
        if args.model == "clef":
            model.ask(text, clef_known_questions())
        else:
            model.extract(text, clairic_readback_fields())
        if i % 2 == 1:
            print(f"[{i // 2 + 1}/{len(states)}] {s['sid']} {time.time() - t0:.0f}s "
                  f"rested {model.throttle.rested_s:.0f}s peak {peak_memory_gb():.1f} GB", flush=True)


def part_rows(args) -> None:
    """Join the cached answers of both models with the truth (no model calls)."""
    states = _load_states()[: args.limit]
    clef, clairic = Clef(backend=_never), Clairic(backend=_never)
    rows, missing = [], 0
    for s, rname, text in _requests(states):
        ca = clef.cached(clef.request(text, clef_known_questions()))
        xa = clairic.cached(clairic.request(text, clairic_readback_fields()))
        if ca is None or xa is None:
            missing += 1
            continue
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
    _save("accuracy.json", rows)
    _save("accuracy_examples.json", {"state": states[0]["sid"],
                                     "json_text": RENDERERS["json"](states[0]["history"], states[0]["known"]),
                                     "words_text": RENDERERS["words"](states[0]["history"], states[0]["known"])})
    print(f"{len(rows)} rows, {missing} probes not answered yet")


def _never(request):
    raise RuntimeError("cache-only")


def _median_wall(call, repeats: int) -> tuple[float, dict]:
    """Median model time over `repeats` uncached calls (the throttle's rest is not counted)."""
    rs = [call() for _ in range(repeats)]
    return statistics.median(r["_meta"]["wall_s"] for r in rs), rs[-1]


def part_anatomy(args) -> None:
    """Latency vs input size and output kind, for one `--model` (one model per process)."""
    states = _load_states()
    variant = f"{args.model}-flash-4bit"
    backend = local_backend(variant)
    tmp = Path(tempfile.mkdtemp())
    cls = Clef if args.model == "clef" else Clairic

    def call(text, payload):
        def run():
            m = cls(cache=Cache(tmp / str(time.perf_counter_ns())), backend=backend)
            return m.ask(text, payload) if args.model == "clef" else m.extract(text, payload)
        return run

    s = states[0]
    render = RENDERERS["json"]
    full = render(s["history"], s["known"])
    cases: dict[str, tuple[str, dict]] = {}
    if args.model == "clef":
        noul = {"q": {"type": "noul", "instructions": "Is A's p99 above 10 ms?"}}
        for n in (1, 4, 8):
            cases[f"windows={n}, 1 noul"] = (render(s["history"][-n:], s["known"]), noul)
        for k in (2, 5, 10, 20):
            cases[f"1 choice, {k} options"] = (full, {"q": {
                "type": "choice", "instructions": "Which option fits the newest window best?",
                "criteria": {f"opt{i}": f"option number {i}" for i in range(k)}}})
        for n in (1, 8, 32):
            cases[f"{n} noul questions"] = (full, {f"q{i}": {
                "type": "noul", "instructions": f"Is CPU {i % 8} busier than {10 * (i // 8 + 1)} %?"}
                for i in range(n)})
    else:
        number = {"type": "number", "instructions": "A's queue length in the newest window"}
        est = {"type": "estimate", "min": 0, "max": 1000, "instructions": "A's p99 latency in ms 10 s later"}
        for n in (1, 4, 8):
            cases[f"windows={n}, 1 number"] = (render(s["history"][-n:], s["known"]), {"x": number})
        cases["5 numbers"] = (full, {f"x{i}": {**number, "instructions": f"value {i}: " + number["instructions"]}
                                     for i in range(5)})
        cases["1 text"] = (full, {"t": {"type": "text",
                                        "instructions": "Describe the trend of A's latency in a few words."}})
        cases["1 estimate"] = (full, {"e": est})
        cases["5 estimates"] = (full, {f"e{i}": {**est, "instructions": f"A's p99 latency in ms {2 * (i + 1)} s later"}
                                       for i in range(5)})
        cases["1 forecast, horizon 20"] = (full, {"f": {"type": "forecast", "min": 0, "max": 1000, "horizon": 20,
                                                        "interval": "step",
                                                        "instructions": "A's p99 latency in ms per window"}})
    call(full + " ", next(iter(cases.values()))[1])()  # warm-up: first shapes compile kernels
    res = {}
    for name, (text, payload) in cases.items():
        med, r = _median_wall(call(text, payload), args.repeats)
        u = r["_meta"]["usage"]
        res[name] = {"chars": len(text), "s": round(med, 3), "input_tokens": u.get("input_tokens"),
                     "output_tokens": u.get("output_tokens"), "passes": u.get("passes")}
        print(name, res[name], flush=True)
    res["peak_memory_gb"] = round(peak_memory_gb(), 2)
    _save(f"anatomy_{args.model}.json", res)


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


PARTS = {"states": part_states, "accuracy": part_accuracy, "rows": part_rows, "anatomy": part_anatomy,
         "summary": part_summary}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=PARTS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--model", choices=["clef", "clairic"], default="clef")
    args = ap.parse_args()
    PARTS[args.part](args)
