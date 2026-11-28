"""Telemetry + current policy  ->  tokens for the student model.

The machine is described as a small *set of entities*, one token each:

  1 global token     known parameters + A's recent arrival-rate history
  3 workload tokens  A, B, C: their telemetry and their part of the current policy
  8 CPU tokens       utilisation, who used it, L3 domain, who may run there now
  2 GPU tokens       temperature, power, current owner

CPUs carry no index, only their L3 domain: CPUs in one domain are
interchangeable, and the model should treat them that way (the transformer is
permutation-equivariant over tokens). That is the same symmetry the CP-SAT
model exploits.

The same function encodes dataset records (training) and live telemetry
(controller), so there is one source of truth for what the model sees.
"""
from __future__ import annotations

import math

import numpy as np

N_W, N_CPU, N_GPU = 3, 8, 2
HISTORY = 8                       # windows of A's arrival rate the model sees
L3 = [0, 0, 0, 0, 1, 1, 1, 1]
WNAMES = ["A", "B", "C"]
CLASSES = ["critical", "interactive", "batch", "best_effort"]

D_GLOBAL = 5 + HISTORY
D_WORK = 3 + 8 + 4 + 3 + len(CLASSES)
D_CPU = 1 + 3 + 2 + 3
D_GPU = 2 + 3


def _log(x: float) -> float:
    return math.log1p(max(float(x), 0.0))


def encode(tel: dict, policy: dict, known: dict, rate_history: list[float]):
    """
    tel           one telemetry window (as emitted by the simulator / eBPF later)
    policy        the policy that was running during that window (policy_dict form)
    known         known_params(spec)
    rate_history  A's arrival rates of the previous windows, oldest first (any length)
    Returns dict of float32 arrays: global (D_GLOBAL,), work (3, D_WORK),
    cpu (8, D_CPU), gpu (2, D_GPU).
    """
    wl = policy["workloads"]
    elig = np.zeros((N_W, N_CPU), dtype=np.float32)
    for w, name in enumerate(WNAMES):
        cpus = wl[name]["preferred_cpus"]
        elig[w, cpus if cpus else list(range(N_CPU))] = 1.0
    owner = [0] * N_GPU                                   # 0 none, 1 B, 2 C
    for w, name in ((1, "B"), (2, "C")):
        for g in wl[name]["gpus"]:
            owner[g] = w

    hist = (list(rate_history) + [tel["a"]["rate"]])[-HISTORY:]
    hist = [hist[0]] * (HISTORY - len(hist)) + hist
    g = np.array([
        known["a_service_ms"], known["a_interference"] * 4, known["a_slo_p99_ms"] / 10,
        (known["thermal_ambient"] - 30) / 10, tel["window_s"],
        *[h / 3000.0 for h in hist],
    ], dtype=np.float32)

    a, b, c = tel["a"], tel["b"], tel["c"]
    win = tel["window_s"]
    telem = [
        [a["rate"] / 3000.0, _log(a["p50_ms"]), _log(a["p99_ms"]), _log(a["queue_len"]),
         _log(a["queue_work_ms"]), a["cpu_cores"] / 4, 0.0, 0.0],
        [b["rate"] / 1000.0, b["buffer"] / 16.0, b["cpu_cores"] / 4, 0, 0, 0, 0, 0],
        [c["work_core_ms"] / win / 4000.0, c["cpu_cores"] / 4, 0, 0, 0, 0, 0, 0],
    ]
    work = np.zeros((N_W, D_WORK), dtype=np.float32)
    for w, name in enumerate(WNAMES):
        p = wl[name]
        cls = np.zeros(len(CLASSES))
        cls[CLASSES.index(p["latency_class"])] = 1
        work[w] = [*np.eye(3)[w], *telem[w],
                   p["cpu_share"] / 100.0, elig[w].sum() / N_CPU, len(p["gpus"]) / N_GPU,
                   float(w == 0 and not p["preferred_cpus"]),
                   *[known["b_value_per_batch"] / 20 if w == 1 else 0,
                     known["c_value_per_core_ms"] if w == 2 else 0, 0], *cls]

    usage = np.array(tel["cpu_usage_by_workload"], dtype=np.float32)   # (3, 8)
    cpu = np.zeros((N_CPU, D_CPU), dtype=np.float32)
    for k in range(N_CPU):
        cpu[k] = [tel["cpu_util"][k], *usage[:, k], *np.eye(2)[L3[k]], *elig[:, k]]

    gpu = np.zeros((N_GPU, D_GPU), dtype=np.float32)
    for k in range(N_GPU):
        gpu[k] = [(tel["gpu_temp"][k] - 60) / 20, tel["gpu_power"][k], *np.eye(3)[owner[k]]]

    return {"global": g, "work": work, "cpu": cpu, "gpu": gpu}


# ------------------------------------------------------------------ targets
# CPU-weight splits, in units of SHARE_STEP %, each workload at least MIN_SHARE %.
# 5 % steps: 153 splits. (Models up to R4 used 10 % steps, 36 splits; `model.load`
# converts them, see expand_share_head.)
SHARE_STEP = 5
MIN_SHARE = 10


def share_combos(step: int, min_share: int = MIN_SHARE) -> list[tuple[int, int, int]]:
    n, lo = 100 // step, min_share // step
    return [(a, b, n - a - b) for a in range(lo, n) for b in range(lo, n - a) if n - a - b >= lo]


SHARE_COMBOS = share_combos(SHARE_STEP)
COMBO_INDEX = {c: i for i, c in enumerate(SHARE_COMBOS)}


def encode_target(policy: dict):
    """Teacher policy -> the three 'questions' the student answers.

    elig  (3, 8) noul      may workload w run on CPU k?
    share ()     choice    which of the share splits (SHARE_COMBOS)?
    gpu   (2,)   choice    owner of each GPU: none / B / C
    Returns None if the policy is outside the answer space (e.g. 5 % shares).
    """
    wl = policy["workloads"]
    elig = np.zeros((N_W, N_CPU), dtype=np.float32)
    for w, name in enumerate(WNAMES):
        cpus = wl[name]["preferred_cpus"]
        elig[w, cpus if cpus else list(range(N_CPU))] = 1.0
    shares = tuple(wl[n]["cpu_share"] // SHARE_STEP for n in WNAMES)
    if shares not in COMBO_INDEX or any(wl[n]["cpu_share"] % SHARE_STEP for n in WNAMES):
        return None
    gpu = np.zeros(N_GPU, dtype=np.int64)
    for w, name in ((1, "B"), (2, "C")):
        for g in wl[name]["gpus"]:
            gpu[g] = w
    return {"elig": elig, "share": np.int64(COMBO_INDEX[shares]), "gpu": gpu}
