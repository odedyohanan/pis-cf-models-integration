"""CP-SAT model: choose cpusets, shares and GPU owners for the next window.

Modelling trick: CPUs inside one L3 domain are interchangeable, so instead of
deciding "may workload w run on CPU k" for every (w, k), we decide *how many*
CPUs of each domain get each sharing pattern:

  pattern p ⊆ {A, B, C}, non-empty    e.g. {A}, {B, C}, {A, B, C} ...
  n[d, p] ∈ 0..|d|                    CPUs in domain d with pattern p

and afterwards map the counts back to concrete CPU numbers. This removes the
huge symmetry (4! orderings per domain) that otherwise slows the solver down.

Shares: s[w] in SHARE_STEP % steps, Σ s = 100 %. For each share combination the fraction
of a CPU that workload w gets under pattern p (weighted fair sharing, all busy)
is a constant, so it is a table lookup (AddElement), not a division.

  cap[w] = Σ_{d,p ∋ w} n[d,p] · frac(p, w | s)           (cores, ×100)

The predictor supplies what is hard to express here:
  - cores A needs to meet its p99 SLO: alone in its L3 domain / sharing the
    domain / sharing its CPUs,
  - GPU speed after thermal throttling, per GPU and owner.

Objective: value of B and C throughput − cost of changes, with A's SLO as a
soft constraint carrying a large penalty.
"""
from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass

from ortools.sat.python import cp_model

from .config import A, B, C, Spec
from .policy import Policy, WorkloadPolicy

SHARE_STEP = 10           # percent (10 % steps keep the solver well inside the 500 ms window)
HUNDRED = 100             # capacity unit: hundredths of a core
W = 3
PATTERNS = [p for r in (1, 2, 3) for p in itertools.combinations(range(W), r)]  # 7 patterns
SHARE_COMBOS = [(a, b, 100 // SHARE_STEP - a - b)
                for a in range(1, 100 // SHARE_STEP) for b in range(1, 100 // SHARE_STEP - a)]


@dataclass
class OptInputs:
    """
    The a_need_* fields are a float (one forecast, teacher v1) or a list with one
    value per scenario (teacher v2). With scenarios, A's SLO gets one slack
    variable per scenario and the penalty is the probability-weighted sum.
    """
    a_need_iso: float | list   # cores A needs if nobody else is in its L3 domain
    a_need_dom: float | list   # ... if others are in its L3 domain but not on its CPUs
    a_need_shared: float | list  # ... if others share its CPUs
    gpu_speed: dict            # (owner, gpu) -> throttle factor over the horizon
    prev: Policy | None        # current policy, to charge for changes
    a_expected_use: float = 0.0  # cores A will actually use on average (rest is lent out)
    scenario_weights: list | None = None


class _Collector(cp_model.CpSolverSolutionCallback):
    """Keeps every improving solution CP-SAT finds: a free pool of candidate policies."""

    def __init__(self, n, s, x):
        super().__init__()
        self.n, self.s, self.x = n, s, x
        self.solutions = []

    def on_solution_callback(self):
        self.solutions.append((
            {k: self.Value(v) for k, v in self.n.items()},
            [self.Value(v) for v in self.s],
            {k: self.Value(v) for k, v in self.x.items()},
            self.ObjectiveValue(),
        ))


def build_policy(counts, svals, xvals, spec: Spec, prev: Policy | None) -> Policy:
    cpus = counts_to_cpus(counts, spec, prev)
    classes = ["critical", "batch", "best_effort"]
    G = spec.machine.n_gpus
    wps = [WorkloadPolicy(
        preferred_cpus=[] if len(cpus[w]) == spec.machine.n_cpus else cpus[w],
        cpu_share=svals[w] * SHARE_STEP,
        latency_class=classes[w],
        gpus=[g for g in range(G) if w != A and xvals[w, g]],
    ) for w in range(W)]
    return Policy(version=0, valid_for_ms=int(spec.policy_period_s * 1000), workloads=wps)


def pattern_counts(policy: Policy, spec: Spec) -> dict:
    """Inverse mapping: concrete cpusets -> n[d, p]."""
    e = policy.eligibility(spec.machine.n_cpus)
    counts = {}
    for d, dom in enumerate(spec.machine.l3_domains):
        for p in PATTERNS:
            counts[d, p] = sum(1 for k in dom if tuple(w for w in range(W) if e[w, k]) == p)
    return counts


def counts_to_cpus(counts: dict, spec: Spec, prev: Policy | None) -> list[list[int]]:
    """Map n[d, p] back to CPU numbers, keeping CPUs on their previous pattern when possible."""
    cpus = [[] for _ in range(W)]
    prev_e = prev.eligibility(spec.machine.n_cpus) if prev else None
    for d, dom in enumerate(spec.machine.l3_domains):
        left = {p: counts[d, p] for p in PATTERNS}
        assignment = {}
        if prev_e is not None:                         # first, keep what did not change
            for k in dom:
                p = tuple(w for w in range(W) if prev_e[w, k])
                if left.get(p, 0) > 0:
                    assignment[k] = p
                    left[p] -= 1
        free = [k for k in dom if k not in assignment]
        for p in PATTERNS:
            for _ in range(left[p]):
                assignment[free.pop(0)] = p
        for k, p in assignment.items():
            for w in p:
                cpus[w].append(k)
    return [sorted(c) for c in cpus]


def solve(spec: Spec, inp: OptInputs, time_limit_s: float = 0.2,
          change_cost: int = 40, slo_penalty: int = 1000,
          num_workers: int = 4, deterministic_time: float | None = None) -> tuple[Policy, dict]:
    """
    time_limit_s: wall-clock budget (what a live controller has).
    deterministic_time: if set, budget in CP-SAT's machine-independent work units
        instead. Results then do not depend on CPU speed or load, so a dataset made
        on slow efficiency cores (or a busy laptop) has the same teacher quality and
        is reproducible. Use with num_workers=1.
    """
    m = cp_model.CpModel()
    G = spec.machine.n_gpus
    doms = spec.machine.l3_domains

    # ---- shares, as one index into the table of allowed combinations ------------
    sc = m.NewIntVar(0, len(SHARE_COMBOS) - 1, "share_combo")
    s = [m.NewIntVar(1, 100 // SHARE_STEP, f"s{w}") for w in range(W)]
    m.AddAllowedAssignments(s + [sc], [list(c) + [i] for i, c in enumerate(SHARE_COMBOS)])

    frac = {}  # (p, w) -> IntVar: hundredths of a core w gets on one CPU with pattern p
    for p in PATTERNS:
        for w in p:
            table = [int(HUNDRED * c[w] / sum(c[v] for v in p)) for c in SHARE_COMBOS]
            f = m.NewIntVar(0, HUNDRED, f"frac{p}{w}")
            m.AddElement(sc, table, f)
            frac[p, w] = f

    # ---- CPU pattern counts per domain -------------------------------------------
    n = {(d, p): m.NewIntVar(0, len(dom), f"n{d}{p}") for d, dom in enumerate(doms) for p in PATTERNS}
    for d, dom in enumerate(doms):
        m.Add(sum(n[d, p] for p in PATTERNS) == len(dom))
    for w in range(W):
        m.Add(sum(n[d, p] for d in range(len(doms)) for p in PATTERNS if w in p) >= 1)

    cap = []
    portion = {}   # (d, p, w) -> capacity w gets from the CPUs of domain d with pattern p
    for w in range(W):
        terms = []
        for d, dom in enumerate(doms):
            for p in PATTERNS:
                if w not in p:
                    continue
                if len(p) == 1:                         # exclusive CPU: full core
                    terms.append(HUNDRED * n[d, p])
                    continue
                t = m.NewIntVar(0, HUNDRED * len(dom), f"t{d}{p}{w}")
                m.AddMultiplicationEquality(t, [n[d, p], frac[p, w]])
                portion[d, p, w] = t
                terms.append(t)
        c = m.NewIntVar(0, HUNDRED * spec.machine.n_cpus, f"cap{w}")
        m.Add(c == sum(terms))
        cap.append(c)

    # ---- A's neighbourhood -------------------------------------------------------
    used = {}
    for d in range(len(doms)):
        for p in PATTERNS:
            used[d, p] = m.NewBoolVar(f"u{d}{p}")
            m.Add(n[d, p] >= 1).OnlyEnforceIf(used[d, p])
            m.Add(n[d, p] == 0).OnlyEnforceIf(used[d, p].Not())
    cpu_shared = m.NewBoolVar("cpu_shared")
    m.AddMaxEquality(cpu_shared, [used[d, p] for d in range(len(doms)) for p in PATTERNS
                                  if A in p and len(p) > 1])
    dom_flags = []
    for d in range(len(doms)):
        a_in = m.NewBoolVar("")
        m.AddMaxEquality(a_in, [used[d, p] for p in PATTERNS if A in p])
        o_in = m.NewBoolVar("")
        m.AddMaxEquality(o_in, [used[d, p] for p in PATTERNS if B in p or C in p])
        both = m.NewBoolVar("")
        m.AddMultiplicationEquality(both, [a_in, o_in])
        dom_flags.append(both)
    dom_shared = m.NewBoolVar("dom_shared")
    m.AddMaxEquality(dom_shared, dom_flags)

    def as_list(v):
        return list(v) if isinstance(v, (list, tuple)) else [v]

    iso, dom_, sh = as_list(inp.a_need_iso), as_list(inp.a_need_dom), as_list(inp.a_need_shared)
    weights = inp.scenario_weights or [1.0 / len(iso)] * len(iso)
    slacks = []
    for k in range(len(iso)):
        need_iso = int(round(iso[k] * HUNDRED))
        need_dom = int(round(dom_[k] * HUNDRED))
        need_sh = int(round(sh[k] * HUNDRED))
        sl = m.NewIntVar(0, HUNDRED * spec.machine.n_cpus * 4, f"a_slack{k}")
        m.Add(cap[A] + sl >= need_iso
              + (need_dom - need_iso) * dom_shared
              + (need_sh - need_dom) * cpu_shared)
        slacks.append(sl)
    # Expected shortfall, weights in per-mille so the objective stays integer.
    wint = [int(round(1000 * w)) for w in weights]
    slack = sum(wi * sl for wi, sl in zip(wint, slacks))

    # ---- A's unused capacity is not wasted (work-conserving sharing) ---------------
    # A is guaranteed cap[A] but on average uses only a_expected_use. The unused
    # part of A's portion on a CPU goes to the other workloads on *that* CPU.
    #   bonus_w ≤ A's portion on the CPUs A shares with w
    #   Σ bonus ≤ A's total spare
    # (the solver maximises, so it hands the spare to whoever is worth more)
    use_a = int(round(inp.a_expected_use * HUNDRED))
    spare_a = m.NewIntVar(0, HUNDRED * spec.machine.n_cpus, "spare_a")
    m.AddMaxEquality(spare_a, [cap[A] - use_a, 0])
    bonus = {w: m.NewIntVar(0, HUNDRED * spec.machine.n_cpus, f"bonus{w}") for w in (B, C)}
    for w in (B, C):
        m.Add(bonus[w] <= sum(portion[d, p, A] for d in range(len(doms)) for p in PATTERNS
                              if A in p and w in p))
    m.Add(bonus[B] + bonus[C] <= spare_a)

    # ---- GPUs ---------------------------------------------------------------------
    x = {(w, g): m.NewBoolVar(f"x{w}{g}") for w in (B, C) for g in range(G)}
    for g in range(G):
        m.Add(x[B, g] + x[C, g] <= 1)

    # B: batches/s = min(GPU capacity, CPU feed).  feed = cap/100 cores · 1000 / cpu_ms
    gpu_b = m.NewIntVar(0, 10**6, "gpu_b")
    m.Add(gpu_b == sum(int(round(1000.0 / spec.b.gpu_ms_per_batch * inp.gpu_speed[B, g])) * x[B, g]
                       for g in range(G)))
    feed_b = m.NewIntVar(0, 10**6, "feed_b")
    m.AddDivisionEquality(feed_b, (cap[B] + bonus[B]) * 10, int(spec.b.cpu_ms_per_batch))
    b_rate = m.NewIntVar(0, 10**6, "b_rate")
    m.AddMinEquality(b_rate, [gpu_b, feed_b])

    # C: CPU work + GPU work, core-ms per second
    c_rate = (cap[C] + bonus[C]) * 10 + sum(
        int(round(spec.c.gpu_core_equiv * 1000 * inp.gpu_speed[C, g])) * x[C, g] for g in range(G))

    # ---- cost of changing layouts / GPU owners ------------------------------------
    change_terms = []
    if inp.prev is not None:
        pc = pattern_counts(inp.prev, spec)
        for key, var in n.items():
            diff = m.NewIntVar(0, 8, "")
            m.AddAbsEquality(diff, var - pc[key])
            change_terms.append(diff)               # each moved CPU counted twice
        owner = inp.prev.gpu_owner(G)
        for g in range(G):
            for w in (B, C):
                change_terms.append(x[w, g].Not() if owner[g] == w else x[w, g])
        # warm start
        for key, var in n.items():
            m.AddHint(var, pc[key])
        for w in range(W):
            m.AddHint(s[w], max(1, inp.prev.workloads[w].cpu_share // SHARE_STEP))

    # Everything ×1000 because the slack is weighted in per-mille.
    m.Maximize(1000 * (int(spec.b.value_per_batch) * b_rate
                       + int(spec.c.value_per_core_ms) * c_rate
                       - change_cost * sum(change_terms))
               - slo_penalty * slack)

    solver = cp_model.CpSolver()
    solver.parameters.num_workers = num_workers
    collector = _Collector(n, s, x)
    for mult in (1, 4):                                   # retry once with more budget
        if deterministic_time is not None:
            solver.parameters.max_deterministic_time = mult * deterministic_time
            solver.parameters.max_time_in_seconds = 60.0   # safety net only
        else:
            solver.parameters.max_time_in_seconds = mult * time_limit_s
        collector.solutions.clear()
        status = solver.Solve(m, collector)
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            break
    else:
        if inp.prev is None:
            raise RuntimeError("CP-SAT found no policy")
        # Safe fallback: keep the current policy for another window.
        return copy.deepcopy(inp.prev), {"status": "FALLBACK", "candidates": [],
                                         "solve_ms": round(solver.WallTime() * 1000, 1)}

    counts = {key: solver.Value(v) for key, v in n.items()}
    best = build_policy(counts, [solver.Value(v) for v in s],
                        {k: solver.Value(v) for k, v in x.items()}, spec, inp.prev)
    # Candidate pool: the improving solutions, best first (the last one found is the best).
    candidates = [build_policy(c, sv, xv, spec, inp.prev)
                  for c, sv, xv, _ in reversed(collector.solutions)]
    info = {
        "status": solver.StatusName(status),
        "solve_ms": round(solver.WallTime() * 1000, 1),
        "dtime": round(solver.deterministic_time, 3),
        "cap_cores": [solver.Value(c) / HUNDRED for c in cap],
        "a_slack_cores": [solver.Value(sl) / HUNDRED for sl in slacks],
        "a_cpu_shared": bool(solver.Value(cpu_shared)),
        "a_dom_shared": bool(solver.Value(dom_shared)),
        "candidates": candidates,
    }
    return best, info
