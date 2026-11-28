"""Turn simulator telemetry and policies into text that Clef and Clairic can read.

The models read text, not arrays. Two styles are compared in E0 and the better one is used afterwards:

- `render_json`: compact JSON of the last windows (numbers rounded), close to the raw data;
- `render_words`: short plain-English sentences with units, the SLO target and trends.

History is a list of `(telemetry, policy)` pairs, oldest first; the policy is the one applied in that window.
"""
from __future__ import annotations

import json
import math

WORKLOADS = ("A", "B", "C")
SLO_P99_MS = 10.0
TRUNCATED = "(older windows truncated)"


def _r(x: float, digits: int = 3) -> float | int:
    """Round to `digits` significant digits; whole numbers become ints."""
    if x is None or isinstance(x, bool):
        return x
    x = float(x)
    if x == 0 or not math.isfinite(x):
        return 0 if x == 0 else x
    r = round(x, digits - 1 - int(math.floor(math.log10(abs(x)))))
    return int(r) if r == int(r) and abs(r) < 1e15 else r


def _window(tel: dict) -> dict:
    a, b, c = tel["a"], tel["b"], tel["c"]
    return {
        "t_s": round(float(tel["t"]), 1),
        "A": {"rate_per_s": _r(a["rate"]), "p50_ms": _r(a["p50_ms"]),
              "p99_ms": _r(a["p99_ms"]) if a.get("p99_valid", True) else None,
              "late_new": a["late_new"], "queue_len": a["queue_len"], "queue_overdue": a["queue_overdue"],
              "queue_oldest_age_ms": _r(a["queue_oldest_age_ms"]), "cpu_cores": _r(a["cpu_cores"])},
        "B": {"batches_per_s": _r(b["rate"]), "buffer": _r(b["buffer"]), "cpu_cores": _r(b["cpu_cores"])},
        "C": {"work_core_ms": _r(c["work_core_ms"]), "cpu_cores": _r(c["cpu_cores"])},
        "cpu_util": [_r(u, 2) for u in tel["cpu_util"]],
        "gpu_temp_c": [_r(x) for x in tel["gpu_temp"]],
        "gpu_power": [_r(x, 2) for x in tel["gpu_power"]],
    }


def _policy_json(policy: dict) -> dict:
    w = policy["workloads"]
    return {k: {"cpus": w[k]["preferred_cpus"], "share": w[k]["cpu_share"], "gpus": w[k]["gpus"]}
            for k in WORKLOADS}


def _fit(parts: list[str], head: str, max_chars: int, join: str) -> str:
    """Keep the newest parts that fit the budget; say so when older ones are dropped."""
    kept: list[str] = []
    budget = max_chars - len(head) - len(TRUNCATED) - 2 * len(join)
    for p in reversed(parts):
        if sum(len(x) + len(join) for x in kept) + len(p) > budget:
            break
        kept.insert(0, p)
    if not kept and parts:  # even one window is too long: cut the newest window itself
        kept = [parts[-1][: max(budget, 0)]]
    note = [TRUNCATED] if len(kept) < len(parts) else []
    return join.join([head] + note + kept)[:max_chars]


def render_json(history: list[tuple[dict, dict]], known: dict, max_chars: int = 12000) -> str:
    """Compact JSON: the known parameters, the current policy and the last windows (oldest first)."""
    head = {"known": {k: _r(v) for k, v in known.items()},
            "slo": {"A_p99_ms_max": SLO_P99_MS},
            "current_policy": _policy_json(history[-1][1])}
    full = json.dumps({**head, "windows": [_window(t) for t, _ in history]}, separators=(",", ":"))
    if len(full) <= max_chars:
        return full
    windows = [json.dumps(_window(t), separators=(",", ":")) for t, _ in history]
    head_txt = json.dumps({**head, "note": TRUNCATED}, separators=(",", ":"))[:-1] + ',"windows":['
    kept: list[str] = []
    for w in reversed(windows):
        if len(head_txt) + sum(len(x) + 1 for x in kept) + len(w) + 2 > max_chars:
            break
        kept.insert(0, w)
    if not kept:
        return (head_txt + "]}")[:max_chars]
    return head_txt + ",".join(kept) + "]}"


def render_policy(policy: dict) -> str:
    w = policy["workloads"]
    parts = []
    for k in WORKLOADS:
        cpus = ",".join(str(c) for c in w[k]["preferred_cpus"]) or "none"
        gpus = ",".join(str(g) for g in w[k]["gpus"]) or "none"
        parts.append(f"{k}: CPUs {cpus}, share {w[k]['cpu_share']}, GPUs {gpus}")
    return "; ".join(parts)


def _trend(name: str, values: list[float], unit: str) -> str | None:
    if len(values) < 2:
        return None
    first, last = values[0], values[-1]
    if abs(last - first) <= 0.1 * max(abs(first), 1.0):
        return f"{name} stayed near {_r(last)}{unit}"
    word = "rose" if last > first else "fell"
    return f"{name} {word} from {_r(first)}{unit} to {_r(last)}{unit} in the last {len(values)} windows"


def _window_words(tel: dict) -> str:
    a, b, c = tel["a"], tel["b"], tel["c"]
    p99 = f"{_r(a['p99_ms'])} ms" if a.get("p99_valid", True) else "unknown (no completions)"
    over = " (ABOVE the SLO)" if a.get("p99_valid", True) and a["p99_ms"] > SLO_P99_MS else ""
    busy = [i for i, u in enumerate(tel["cpu_util"]) if u >= 0.95]
    return (f"At t={round(float(tel['t']), 1)} s: A gets {_r(a['rate'])} requests/s, p99 latency {p99}{over}, "
            f"{a['queue_len']} requests waiting ({a['queue_overdue']} overdue), {a['late_new']} late, "
            f"using {_r(a['cpu_cores'])} CPU cores; B trains {_r(b['rate'])} batches/s using "
            f"{_r(b['cpu_cores'])} CPU cores; C does {_r(c['work_core_ms'])} core-ms of work using "
            f"{_r(c['cpu_cores'])} CPU cores; "
            f"busy CPUs: {','.join(map(str, busy)) or 'none'}; "
            + ", ".join(f"GPU {i} at {_r(x)} C" for i, x in enumerate(tel["gpu_temp"])) + ".")


def render_words(history: list[tuple[dict, dict]], known: dict, max_chars: int = 6000) -> str:
    """Plain-English summary: goal, current policy, trends, then one sentence per window (newest last)."""
    tels = [t for t, _ in history]
    trends = [x for x in (
        _trend("A p99 latency", [t["a"]["p99_ms"] for t in tels if t["a"].get("p99_valid", True)], " ms"),
        _trend("A queue", [t["a"]["queue_len"] for t in tels], " requests"),
        _trend("B training rate", [t["b"]["rate"] for t in tels], " batches/s"),
    ) if x]
    head = (f"A machine with 8 CPUs and 2 GPUs runs three workloads. A is a latency-critical service "
            f"(SLO: p99 latency at most {SLO_P99_MS:g} ms). B is GPU training. C is best-effort work. "
            f"Each window is 0.5 s. A's mean service time is about {_r(known.get('a_service_ms', 0))} ms. "
            f"Current policy: {render_policy(history[-1][1])}. "
            + (" ".join(t + "." for t in trends) + " " if trends else ""))
    return _fit([_window_words(t) for t in tels], head.strip(), max_chars, "\n")


def render_diff(current: dict, candidate: dict) -> str:
    """How a candidate policy differs from the current one, in short words."""
    cw, nw = current["workloads"], candidate["workloads"]
    owner_now = {c: k for k in WORKLOADS for c in cw[k]["preferred_cpus"]}
    owner_new = {c: k for k in WORKLOADS for c in nw[k]["preferred_cpus"]}
    changes = []
    for cpu in sorted(set(owner_now) | set(owner_new)):
        a, b = owner_now.get(cpu, "nobody"), owner_new.get(cpu, "nobody")
        if a != b:
            changes.append(f"move CPU {cpu} from {a} to {b}")
    for k in WORKLOADS:
        if cw[k]["cpu_share"] != nw[k]["cpu_share"]:
            changes.append(f"{k} share {cw[k]['cpu_share']} -> {nw[k]['cpu_share']}")
    gpu_now = {g: k for k in WORKLOADS for g in cw[k]["gpus"]}
    gpu_new = {g: k for k in WORKLOADS for g in nw[k]["gpus"]}
    for g in sorted(set(gpu_now) | set(gpu_new)):
        a, b = gpu_now.get(g, "nobody"), gpu_new.get(g, "nobody")
        if a != b:
            changes.append(f"GPU {g} from {a} to {b}")
    return "; ".join(changes) if changes else "no change"


RENDERERS = {"json": render_json, "words": render_words}


def chosen() -> str:
    """The renderer E0 picked (results/e0/choice.json); 'words' if E0 has not been run."""
    import pathlib
    f = pathlib.Path("results/e0/choice.json")
    return json.loads(f.read_text())["renderer"] if f.is_file() else "words"
