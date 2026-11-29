"""Controllers: telemetry in, Policy out.

StaticController   always returns the same policy (the baselines).
MPCController      model predictive control:
                     1. estimate state from telemetry (arrival rate, backlog, temps)
                     2. predict with the RK4 fluid model / queueing theory
                     3. optimise with CP-SAT
                     4. check the chosen policy with the predictor; if it misses the
                        SLO, ask for more headroom and solve again
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np

from .config import A, B, C, Spec, throttle_factor
from .optimizer import OptInputs, solve
from .policy import Policy, WorkloadPolicy
from .predictor import FluidPredictor, rk4


def example_policy() -> Policy:
    """The policy sketched in the conversation (plus GPUs for B)."""
    return Policy(version=1, valid_for_ms=500, workloads=[
        WorkloadPolicy([0, 1, 2, 3], 40, "critical"),
        WorkloadPolicy([4, 5, 6, 7], 30, "batch", gpus=[0, 1]),
        WorkloadPolicy([], 30, "best_effort"),
    ])


def isolated_policy() -> Policy:
    """A sensible hand-made static policy: A alone on its own L3 domain."""
    return Policy(version=1, valid_for_ms=500, workloads=[
        WorkloadPolicy([0, 1, 2, 3], 40, "critical"),
        WorkloadPolicy([4, 5, 6, 7], 50, "batch", gpus=[0, 1]),
        WorkloadPolicy([4, 5, 6, 7], 10, "best_effort"),
    ])


class StaticController:
    def __init__(self, policy: Policy, name: str):
        self.policy, self.name = policy, name

    def initial_policy(self) -> Policy:
        return self.policy

    def decide(self, telemetry: dict) -> Policy:
        return self.policy


class RateEstimator:
    """EWMA of A's arrival rate plus EWMA of how much it jumps between windows."""

    def __init__(self, alpha: float = 0.5):
        self.alpha, self.rate, self.vol = alpha, None, 0.0

    def update(self, observed: float) -> None:
        if self.rate is None:
            self.rate = observed
            return
        jump = abs(observed - self.rate)
        self.vol = (1 - self.alpha) * self.vol + self.alpha * jump
        # react fast upwards (bursts hurt), slowly downwards
        a = 0.8 if observed > self.rate else self.alpha
        self.rate = (1 - a) * self.rate + a * observed

    def forecast_peak(self, window_s: float) -> float:
        noise = 2.0 * math.sqrt(max(self.rate, 1.0) / window_s)   # Poisson counting noise
        return self.rate + 1.5 * self.vol + noise


def make_teacher(name: str, spec: Spec, num_workers: int = 4,
                 deterministic_time: float | None = None):
    """Factory used by the experiment and dataset scripts."""
    kw = dict(num_workers=num_workers, deterministic_time=deterministic_time)
    if name == "mpc_v1":
        return MPCController(spec, **kw)
    if name == "mpc_v2":
        return MPCControllerV2(spec, **kw)
    raise ValueError(name)


class MPCController:
    """Teacher v1: one forecast (peak arrival rate), one CP-SAT solve, RK4 check."""
    name = "mpc_v1"

    def __init__(self, spec: Spec, horizon_s: float = 2.0, thermal_horizon_s: float = 10.0,
                 num_workers: int = 4, deterministic_time: float | None = None):
        self.spec = spec
        self.num_workers = num_workers
        self.deterministic_time = deterministic_time
        self.pred = FluidPredictor(spec, horizon_s=horizon_s)
        self.thermal_horizon = thermal_horizon_s
        self.est = RateEstimator()
        self.policy: Policy | None = None
        self.version = 1
        self.log: list[dict] = []

    def initial_policy(self) -> Policy:
        self.policy = isolated_policy()
        return self.policy

    def gpu_speeds(self, temps: list[float]) -> dict:
        """Average throttle factor over the thermal horizon if GPU g is given to w (RK4)."""
        th = self.spec.thermal
        out = {}
        for w, power in ((B, 1.0), (C, self.spec.c.gpu_power)):
            for g, t0 in enumerate(temps):
                def f(_t, y):
                    return np.array([th.heat * power * throttle_factor(y[0], th)
                                     - th.cool * (y[0] - th.ambient)])
                _, traj = rk4(f, np.array([t0]), 0.0, self.thermal_horizon, 0.5)
                out[w, g] = float(np.mean([throttle_factor(y[0], th) for y in traj]))
        return out

    def decide(self, tel: dict) -> Policy:
        t0 = time.perf_counter()
        sp = self.spec
        self.est.update(tel["a"]["rate"])
        lam = self.est.forecast_peak(tel["window_s"])
        backlog = tel["a"]["queue_work_ms"] / 1000.0                 # core-seconds
        state = {"q_a": backlog, "buf_b": tel["b"]["buffer"], "temps": tel["gpu_temp"]}
        # Drain the backlog over ~1 s rather than instantly.
        drain = backlog / 1.0

        speeds = self.gpu_speeds(tel["gpu_temp"])
        margin, tries = 1.0, 0
        while True:
            need = self.pred.a_cores_needed
            inp = OptInputs(
                a_need_iso=need(lam * margin, interference=False, delay_class=None) + drain,
                a_need_dom=need(lam * margin, interference=True, delay_class=None) + drain,
                a_need_shared=need(lam * margin, interference=True, delay_class="critical") + drain,
                gpu_speed=speeds,
                prev=self.policy,
                # average use, with interference: what A really consumes of its guarantee
                a_expected_use=self.est.rate * sp.a.service_ms / 1000.0
                * (1 + sp.a.interference) + drain,
            )
            policy, info = solve(sp, inp, num_workers=self.num_workers,
                                 deterministic_time=self.deterministic_time)
            info.pop("candidates", None)          # v1 uses only the best solution
            predicted = self.pred.predict(policy, state, lam)
            tries += 1
            if predicted["a_p99_ms"] <= sp.a.slo_p99_ms or tries >= 3:
                break
            margin *= 1.15

        self.version += 1
        policy.version = self.version
        policy.predicted = {k: v for k, v in predicted.items() if k != "q_a_end"}
        self.log.append({"t": tel["t"], "lam_est": round(lam), "info": info,
                         "decide_ms": round((time.perf_counter() - t0) * 1000, 1), "tries": tries})
        self.policy = policy
        return policy


class ScenarioEstimator(RateEstimator):
    """
    RateEstimator plus a Monte Carlo view of the next window, built only from telemetry:
    keep the history of window-to-window rate ratios and use their quantiles as
    equally likely scenarios ("empirical bootstrap"). No knowledge of the hidden
    burst process is used: if bursts happened before, they show up as big ratios.
    """

    def __init__(self, k: int = 8, history: int = 240):
        super().__init__()
        self.k, self.history = k, history
        self.observed: list[float] = []

    def update(self, observed: float) -> None:
        super().update(observed)
        self.observed = (self.observed + [observed])[-self.history:]

    def scenarios(self, window_s: float) -> tuple[list[float], list[float]]:
        if len(self.observed) < 10:                        # not enough history yet
            return [self.forecast_peak(window_s)], [1.0]
        obs = np.array(self.observed)
        ratios = obs[1:] / np.maximum(obs[:-1], 1.0)
        qs = (np.arange(self.k) + 0.5) / self.k
        base = max(self.rate, obs[-1])
        lams = [float(base * r) for r in np.quantile(ratios, qs)]
        return lams, [1.0 / self.k] * self.k


class MPCControllerV2(MPCController):
    """
    Teacher v2 = v1 plus two upgrades:
      1. Scenario-based optimisation: CP-SAT protects A's SLO against K equally
         likely next-window arrival rates (expected shortfall), not one peak guess.
      2. Candidate ranking: every improving solution CP-SAT found (plus "keep the
         current policy") is re-scored by the RK4 fluid model, which uses the true
         CPU-sharing rule instead of the optimizer's linear approximation.
    """
    name = "mpc_v2"
    max_candidates = 8
    slo_weight = 10_000.0      # value units per (scenario-weighted) 100 % SLO overshoot
    change_weight = 20.0       # value units per changed cpuset bit / GPU owner

    def __init__(self, spec: Spec, **kw):
        super().__init__(spec, **kw)
        self.est = ScenarioEstimator()

    def score(self, cand: Policy, pred: dict, weights: list[float]) -> tuple[float, float]:
        sp = self.spec
        value = sp.b.value_per_batch * pred["b_batches_per_s"] + sp.c.value_per_core_ms * pred["c_core_ms_per_s"]
        over = sum(w * min(3.0, max(0.0, (p - sp.a.slo_p99_ms) / sp.a.slo_p99_ms))
                   for w, p in zip(weights, pred["a_p99_scenarios_ms"]))
        changes = 0
        if self.policy is not None:
            n_cpus, n_gpus = sp.machine.n_cpus, sp.machine.n_gpus
            changes = int((cand.eligibility(n_cpus) != self.policy.eligibility(n_cpus)).sum())
            changes += sum(a != b for a, b in zip(cand.gpu_owner(n_gpus), self.policy.gpu_owner(n_gpus)))
        return value - self.slo_weight * over - self.change_weight * changes, over

    def decide(self, tel: dict) -> Policy:
        t0 = time.perf_counter()
        sp = self.spec
        self.est.update(tel["a"]["rate"])
        lams, weights = self.est.scenarios(tel["window_s"])
        lam_mean = float(np.dot(lams, weights))
        backlog = tel["a"]["queue_work_ms"] / 1000.0
        state = {"q_a": backlog, "buf_b": tel["b"]["buffer"], "temps": tel["gpu_temp"]}
        drain = backlog / 1.0
        need = self.pred.a_cores_needed

        inp = OptInputs(
            a_need_iso=[need(l, interference=False, delay_class=None) + drain for l in lams],
            a_need_dom=[need(l, interference=True, delay_class=None) + drain for l in lams],
            a_need_shared=[need(l, interference=True, delay_class="critical") + drain for l in lams],
            gpu_speed=self.gpu_speeds(tel["gpu_temp"]),
            prev=self.policy,
            a_expected_use=lam_mean * sp.a.service_ms / 1000.0 * (1 + sp.a.interference) + drain,
            scenario_weights=weights,
        )
        best, info = solve(sp, inp, num_workers=self.num_workers,
                                 deterministic_time=self.deterministic_time)
        pool = info.pop("candidates", [])[: self.max_candidates] or [best]
        if self.policy is not None:
            pool = pool + [copy.deepcopy(self.policy)]       # "change nothing" is always an option
        seen, ranked = set(), []
        for i, cand in enumerate(pool):
            key = cand.to_json().split('"workloads"')[1]
            if key in seen:
                continue
            seen.add(key)
            pred = self.pred.predict(cand, state, lam_mean, lam_scenarios=lams)
            s, over = self.score(cand, pred, weights)
            ranked.append((s, i, cand, pred, over))
        ranked.sort(key=lambda r: -r[0])
        s, idx, policy, pred, over = ranked[0]

        self.version += 1
        policy = copy.deepcopy(policy)
        policy.version = self.version
        policy.predicted = {
            "a_p99_ms": pred["a_p99_ms"],
            "a_p99_scenarios_ms": [round(p, 1) if math.isfinite(p) else math.inf
                                   for p in pred["a_p99_scenarios_ms"]],
            "b_batches_per_s": pred["b_batches_per_s"],
            "c_core_ms_per_s": pred["c_core_ms_per_s"],
            "gpu_temp_end": pred["gpu_temp_end"],
        }
        self.log.append({
            "t": tel["t"], "lam_est": round(lam_mean), "lam_scenarios": [round(l) for l in lams],
            "info": info, "n_candidates": len(ranked),
            # 0 = CP-SAT's own best won; >0 = RK4 preferred another; == len(pool)-1 may be "keep"
            "chosen_rank": idx, "kept_current": idx == len(pool) - 1 and self.policy is not None,
            "score": round(s, 1), "expected_slo_overshoot": round(over, 4),
            "decide_ms": round((time.perf_counter() - t0) * 1000, 1), "tries": 1,
        })
        self.policy = policy
        return policy


class StudentController:
    """
    Step 3: the learned model as a controller. One forward pass per window (~1 ms),
    no solver, no RK4. Reports its own confidence with every policy.
    """
    name = "student"

    def __init__(self, spec: Spec, model_path: str, threads: int = 1,
                 sample_seed: int | None = None, margin: float | dict = 0.0,
                 repair: str = "model", midpoint: float = 0.0):
        import torch

        from .randomize import known_params
        from .student.model import load
        torch.set_num_threads(threads)
        self.torch = torch
        self.spec = spec
        self.model, self.norm, self.meta = load(model_path)
        self.known = known_params(spec)
        self.history: list[float] = []
        self.policy: Policy | None = None
        self.version = 1
        self.log: list[dict] = []
        # None = greedy; an int = sample each answer from the model's distribution
        self.rng = np.random.default_rng(sample_seed) if sample_seed is not None else None
        self.margin = margin            # greedy decode hysteresis (see student.model.decode)
        self.repair = repair            # evaluation-time repair; independent of training repair
        self.midpoint = midpoint
        from .reference import training_repair
        self.training_repair = training_repair(self.meta)   # recorded only, never used to decode

    def initial_policy(self) -> Policy:
        self.policy = isolated_policy()
        return self.policy

    def decide(self, tel: dict) -> Policy:
        from .dataset import policy_dict
        from .policy import policy_from_dict
        from .student.data import normalise_one
        from .student.features import encode
        from .student.model import decode

        t0 = time.perf_counter()
        cur = policy_dict(self.policy)
        x = encode(tel, cur, self.known, self.history)
        self.history.append(tel["a"]["rate"])
        with self.torch.no_grad():
            out = self.model(normalise_one(x, self.norm, cur))
        pdict, conf = decode(out, 0, current=cur, calib=self.meta.get("calib_policy"), rng=self.rng,
                             margin=self.margin, repair=self.repair, midpoint=self.midpoint)
        self.version += 1
        policy = policy_from_dict(pdict, version=self.version,
                                  valid_for_ms=int(self.spec.policy_period_s * 1000))
        policy.predicted = {"confidence": {k: round(v, 3) for k, v in conf.items()}}
        self.log.append({"t": tel["t"], "info": {"status": "MODEL"}, "confidence": conf,
                         "changed": pdict["workloads"] != cur["workloads"],
                         "repaired": bool(conf.get("repaired", 0.0)),
                         "decide_ms": round((time.perf_counter() - t0) * 1000, 2)})
        self.policy = policy
        return policy


# ------------------------------------------------------------------ simple feedback baseline
ADAPTIVE_GRID = [dict(h0=h0, r_hi=r_hi, hold=hold)
                 for h0 in (1.25, 1.5, 2.0) for r_hi in (0.6, 0.9) for hold in (2, 6)]
C_CPUSETS = [[], [4, 5, 6, 7], [6, 7], [7]]       # C's cpuset by A-pressure level (empty = any CPU)


class AdaptiveController:
    """
    Non-ML feedback baseline (docs/adaptive_baseline.md). Every window:
      1. A pressure level L in 0..3: up one level at once on trouble (p99 > r_hi*SLO or more than one
         SLO of queued work), down one level after `hold` consecutive calm windows.
      2. C's cpuset shrinks with L (C always wants every core; this limits interference with A).
      3. Shares proportional to estimated needs: A from rate, service time, interference and backlog
         (× headroom h0 + 0.5 L); B from its observed batch rate, boosted when its buffer runs low;
         C the rest. Nearest split on the students' 5 % grid, changed only if it moves >= 10 points.
    Both GPUs belong to B; A and B may run on every CPU.
    Uses only telemetry the learned policies also see, plus known_params and fixed machine constants.
    """
    name = "adaptive"

    def __init__(self, spec: Spec, h0: float = 1.5, r_hi: float = 0.9, hold: int = 2):
        from .randomize import known_params
        from .student.features import SHARE_COMBOS, SHARE_STEP
        self.spec, self.known = spec, known_params(spec)
        self.h0, self.r_hi, self.hold = h0, r_hi, hold
        self.combos = np.array(SHARE_COMBOS, dtype=float) * SHARE_STEP
        self.level, self.calm = 0, 0
        self.shares = (60, 30, 10)
        self.version = 1
        self.log: list[dict] = []

    def _policy(self) -> Policy:
        a, b, c = self.shares
        return Policy(version=self.version, valid_for_ms=int(self.spec.policy_period_s * 1000), workloads=[
            WorkloadPolicy([], a, "critical"),
            WorkloadPolicy([], b, "batch", gpus=list(range(self.spec.machine.n_gpus))),
            WorkloadPolicy(list(C_CPUSETS[self.level]), c, "best_effort"),
        ])

    def initial_policy(self) -> Policy:
        return self._policy()

    def decide(self, tel: dict) -> Policy:
        t0 = time.perf_counter()
        k, a, b = self.known, tel["a"], tel["b"]
        slo = k["a_slo_p99_ms"]
        trouble = a["p99_ms"] > self.r_hi * slo or a["queue_work_ms"] > slo
        calm = a["p99_ms"] < 0.5 * slo and a["queue_work_ms"] < 0.2 * slo
        if trouble:
            self.level, self.calm = min(self.level + 1, len(C_CPUSETS) - 1), 0
        elif calm:
            self.calm += 1
            if self.calm >= self.hold:
                self.level, self.calm = max(self.level - 1, 0), 0
        else:
            self.calm = 0
        n_cpu = self.spec.machine.n_cpus
        need_a = (a["rate"] * k["a_service_ms"] / 1000 * (1 + k["a_interference"])
                  + a["queue_work_ms"] / 1000 / self.spec.policy_period_s) * (self.h0 + 0.5 * self.level)
        fill = b["buffer"] / self.spec.b.buffer_cap
        boost = 1.5 if fill < 0.25 else 1.0 if fill < 0.75 else 0.8
        need_b = max(b["rate"] * k["b_cpu_ms_per_batch"] / 1000 * boost, 0.5)
        need_c = max(n_cpu - need_a - need_b, 0.0)
        target = 100 * np.array([need_a, need_b, need_c]) / (need_a + need_b + need_c)
        best = self.combos[np.argmin(np.abs(self.combos - target).sum(axis=1))]
        if np.abs(best - np.array(self.shares)).sum() >= 10:
            self.shares = tuple(int(x) for x in best)
        self.version += 1
        self.log.append({"t": tel["t"], "level": self.level, "shares": self.shares,
                         "overdue": a.get("queue_overdue", 0),          # evaluation only, not used above
                         "decide_ms": (time.perf_counter() - t0) * 1000})
        return self._policy()
