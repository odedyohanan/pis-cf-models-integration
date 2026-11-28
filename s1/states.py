"""The state bank (spec §6.5): real states from R6 episodes, with simulator branches as ground truth.

For each sampled state (window `t` of an R6 episode on a development seed) we keep:

- `history`: the last 8 windows as (telemetry, policy that ran in that window), oldest first, as in
  `s1.probe` and the renderers; `controller_history(state)` gives the foundation's controller convention;
- `current`: the policy in force in window t, `known`: the scenario's known parameters;
- K = 5 candidates: R6 greedy first, then distinct R6 samples, keep-current last;
- `branch[k, b, h, m]`: candidate k held for H windows in a copy of the real simulator whose future
  randomness is redrawn (branch b uses the same reseed for every candidate: common random numbers);
- labels: `problem_now` (SLO v2 violation in window t), `onset_within_h` (the frozen incident rule on the
  real R6 episode: an incident starts in (t, t + 20]), `scores` (the objective per candidate) and `best`.

Generation writes one shard per seed with a done marker, so a stopped run resumes where it stopped; the
shards are then merged into `states.parquet` + `branches.npz`.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import s1  # noqa: F401  (foundation on sys.path)

ROOT = Path(__file__).resolve().parent.parent
BANK_DIR = Path("results/raw/states")
METRICS = ["a_p99_ms", "a_queue_len", "a_queue_work_ms", "a_late_new", "a_slo_v2", "b_rate", "c_work_core_ms",
           "value_s"]
K, B, H, HISTORY, OBJ_H = 5, 8, 20, 8, 3
BASE_CKPT = "models/rl_r6/final.pt"


@dataclass
class State:
    sid: str
    seed: int
    kind: str                                   # "normal" | "degraded"
    t: int                                      # window index in the episode
    split: str                                  # "train" | "test" (by seed)
    history: list[tuple[dict, dict]]            # (telemetry, policy that ran in that window), oldest first
    known: dict
    current: dict                               # policy in force in window t
    candidates: list[dict]                      # K; 0 = R6 greedy, last = keep-current
    cand_source: list[str]                      # "greedy" | "sample" | "perturb" | "current"
    problem_now: bool
    onset_within_h: bool
    scores: np.ndarray = field(repr=False)      # objective per candidate, shape (K,)
    best: int = 0
    branch: np.ndarray = field(default=None, repr=False)   # (K, B, H, M)


# --------------------------------------------------------------------------- small pieces

def split_of(seed: int) -> str:
    return "test" if seed % 5 == 4 else "train"


def spec_of(state: State):
    """The scenario spec (normal and degraded seeds both start from `make_spec(seed)`)."""
    from pis.adapters import make_spec
    return make_spec(state.seed)


def step_a_params():
    from pis.evaluator import Params
    return Params.from_dict(json.loads((ROOT / "foundation/configs/step_a.json").read_text())["params"])


def incident_rule() -> tuple[object, int, int]:
    """(IncidentRule, warmup, H) from foundation/configs/incident.json."""
    from pis.phase_b.incidents import IncidentRule
    c = json.loads((ROOT / "foundation/configs/incident.json").read_text())
    return IncidentRule(c["k"], c["interval"], c["majority"]), c["warmup"], c["H"]


def onset_flags(viol: np.ndarray, active: np.ndarray, ts: list[int]) -> list[bool]:
    """`onset_within(t, H)` of the frozen rule on a whole episode's violation series, for each t."""
    from pis.phase_b.incidents import label_series, onset_within
    rule, warmup, h = incident_rule()
    lab = label_series(viol, active, rule, warmup)
    return [bool(onset_within(lab, t, h)) for t in ts]


def tel_metrics(tel: dict, spec) -> np.ndarray:
    from sim.slo import window_violation
    a = tel["a"]
    value = (spec.b.value_per_batch * tel["b"]["batches"] + spec.c.value_per_core_ms * tel["c"]["work_core_ms"])
    return np.array([a["p99_ms"], a["queue_len"], a["queue_work_ms"], a["late_new"],
                     float(window_violation(tel, spec.a.slo_p99_ms, "v2")), tel["b"]["rate"],
                     tel["c"]["work_core_ms"], value / tel["window_s"]], dtype=np.float64)


def objective(spec, branch_k: np.ndarray, h: int = OBJ_H, params=None) -> float:
    """Step A's evaluator score on real branch outcomes: mean over branches and the first `h` windows of
    `reward_from_state` (value/s / 1000 - slo_lam x p99 overshoot) - `queue_penalty` (mu x A queued work)."""
    from pis.reward import queue_penalty, reward_from_state
    p = params or step_a_params()
    x = np.asarray(branch_k, dtype=np.float64)[:, :h]
    i = {m: METRICS.index(m) for m in ("a_p99_ms", "a_queue_work_ms", "b_rate", "c_work_core_ms")}
    vals = []
    for row in x.reshape(-1, x.shape[-1]):
        st = {"a.p99_ms": row[i["a_p99_ms"]], "a.queue_work_ms": row[i["a_queue_work_ms"]],
              "b.rate": row[i["b_rate"]], "c.work_core_ms": row[i["c_work_core_ms"]]}
        vals.append(reward_from_state(spec, st, spec.policy_period_s, p.slo_lam) - queue_penalty(spec, st, p.mu))
    return float(np.mean(vals))


def controller_history(state: State) -> list[tuple[dict, dict]]:
    """History in the foundation's controller convention (`pis.harness.Controller`, `rollout_batch`): older
    pairs are (telemetry, policy applied in the window after it), the newest is (telemetry, policy in force)."""
    h = state.history
    return [(h[i][0], h[i + 1][1]) for i in range(len(h) - 1)] + [(h[-1][0], state.current)]


# --------------------------------------------------------------------------- candidates and branches

def make_candidates(proposal: tuple[dict, list[dict]], current: dict, spec, rng: np.random.Generator,
                    k: int = K) -> tuple[list[dict], list[str]]:
    """Greedy, the first distinct valid samples, keep-current: exactly `k` policies.

    Greedy and keep-current are kept even when they are the same policy (indices 0 and k-1 stay meaningful);
    the middle slots never repeat either of them. Missing samples are filled with random valid perturbations
    of the current policy (marked "perturb").
    """
    import copy

    from pis.candidates import is_valid, policy_key, random_valid_policies
    greedy, samples = proposal
    seen = {policy_key(greedy), policy_key(current)}
    mid, src = [], []
    for p in samples:
        if len(mid) == k - 2:
            break
        if is_valid(p) and policy_key(p) not in seen:
            seen.add(policy_key(p))
            mid.append(p)
            src.append("sample")
    tries = 0
    while len(mid) < k - 2 and tries < 50:
        tries += 1
        p = random_valid_policies(spec, current, 1, 0.25, rng)[0]
        if policy_key(p) not in seen:
            seen.add(policy_key(p))
            mid.append(p)
            src.append("perturb")
    if len(mid) < k - 2:
        raise RuntimeError("could not build distinct candidates")
    return [greedy, *mid, copy.deepcopy(current)], ["greedy", *src, "current"]


def branch_outcomes(clone, run_window, cands: list[dict], spec, b: int, h: int, reseed0: int) -> np.ndarray:
    """(K, b, h, M): each candidate held for h windows in `clone(reseed0 + j)`, j < b.

    `clone(reseed)` returns an independent copy of the real system; `run_window(sim, policy_dict)` runs one
    window and returns its telemetry. Branch j uses the same reseed for every candidate.
    """
    out = np.empty((len(cands), b, h, len(METRICS)), dtype=np.float64)
    for i, c in enumerate(cands):
        for j in range(b):
            sim = clone(reseed0 + j)
            for s in range(h):
                out[i, j, s] = tel_metrics(run_window(sim, c), spec)
    return out


class _Brancher:
    """R6 acting greedily (the episode is identical to `BaseGreedyController`'s); at the chosen windows it
    also builds the candidates and branches the real system before the run goes on."""

    def __init__(self, spec, picks: set[int], b: int, h: int, seed: int, n_samples: int = 30):
        from pis.harness import BaseGreedyController
        self.inner = BaseGreedyController(spec, BASE_CKPT)
        self.spec, self.picks, self.b, self.h, self.seed = spec, picks, b, h, seed
        self.n_samples = n_samples
        self.cand_rng = np.random.default_rng(seed + 7_000_000)
        self.sim = self.dsim = None
        self.captured: dict[int, tuple] = {}

    def attach_sim(self, sim):
        self.sim = sim

    def attach_dsim(self, dsim):
        self.dsim = dsim

    def decide(self, tel, current, history):
        idx = len(history) - 1
        if idx not in self.picks:
            return self.inner.decide(tel, current, history)
        t0 = time.perf_counter()
        greedy, samples = self.inner.base.propose(tel, current, self.n_samples, self.cand_rng)
        ms = (time.perf_counter() - t0) * 1000.0
        cands, src = make_candidates((greedy, samples), current, self.spec, self.cand_rng)
        if self.dsim is not None:
            clone, run = self.dsim.clone, lambda s, p: s.run_window(p)
        else:
            from pis.adapters import clone_sim
            from sim.policy import policy_from_dict
            clone, run = (lambda r: clone_sim(self.sim, r)), (lambda s, p: s.run_window(policy_from_dict(p)))
        br = branch_outcomes(clone, run, cands, self.spec, self.b, self.h, self.seed * 1_000_000 + idx * 100)
        self.captured[idx] = (current, cands, src, br)
        return greedy, {"decide_ms": ms}


# --------------------------------------------------------------------------- one shard (one seed)

@dataclass(frozen=True)
class BankConfig:
    b: int = B
    h: int = H
    history: int = HISTORY
    normal_per_seed: int = 4
    degraded_per_seed: int = 2          # one from the 20 windows before an onset when there is one
    normal_s: float = 60.0
    degraded_s: float = 300.0
    pre_onset_only: bool = False        # degraded: keep only states from the 20 windows before an onset


def _pick_normal(n_windows: int, cfg: BankConfig, seed: int) -> list[int]:
    lo, hi = cfg.history - 1, n_windows - 1 - cfg.h
    rng = np.random.default_rng(seed)
    return sorted(int(x) for x in rng.choice(np.arange(lo, hi + 1), size=min(cfg.normal_per_seed, hi - lo + 1),
                                             replace=False))


def _pick_degraded(onsets: list[int], n_windows: int, cfg: BankConfig, seed: int) -> list[int]:
    lo, hi = cfg.history - 1, n_windows - 1 - cfg.h
    rng = np.random.default_rng(seed)
    pre = sorted({t for o in onsets for t in range(o - 20, o) if lo <= t <= hi})
    if cfg.pre_onset_only:
        return sorted(int(x) for x in rng.choice(pre, size=min(cfg.degraded_per_seed, len(pre)), replace=False)) \
            if pre else []
    picks = set()
    if pre:
        picks.update(int(x) for x in rng.choice(pre, size=min(cfg.degraded_per_seed // 2 or 1, len(pre)),
                                                replace=False))
    rest = [t for t in range(lo, hi + 1) if t not in picks]
    need = cfg.degraded_per_seed - len(picks)
    picks.update(int(x) for x in rng.choice(rest, size=min(need, len(rest)), replace=False))
    return sorted(picks)


def build_shard(kind: str, seed: int, cfg: BankConfig = BankConfig()) -> tuple[list[dict], dict[str, np.ndarray]]:
    """States of one seed (JSON-ready dicts without the branch array) and their branch arrays by sid."""
    import dataclasses

    import pis.adapters as a
    from pis.harness import BaseGreedyController, run_scenario
    from pis.phase_b.incidents import label
    from s1.probe import _pairs_degraded, _pairs_normal
    from sim.slo import window_violation
    rule, warmup, _ = incident_rule()
    if kind == "normal":
        spec = a.make_spec(seed)
        n = int(round(cfg.normal_s / spec.policy_period_s))
        picks = _pick_normal(n, cfg, seed)
        ctl = _Brancher(spec, set(picks), cfg.b, cfg.h, seed)
        recs = run_scenario(seed, ctl, cfg.normal_s)
        pairs = _pairs_normal(recs)
    elif kind == "degraded":
        from pis.phase_b.episode import run_episode
        from pis.phase_b.scenarios import scenario_for
        sc = dataclasses.replace(scenario_for(seed), duration_s=cfg.degraded_s)
        spec = sc.spec
        first = run_episode(sc, BaseGreedyController(spec, BASE_CKPT), "r6")
        lab = label(first, rule, warmup)
        picks = _pick_degraded([i.onset for i in lab.incidents], len(first), cfg, seed)
        ctl = _Brancher(spec, set(picks), cfg.b, cfg.h, seed)
        recs = run_episode(sc, ctl, "r6")
        if any(r1["tel"] != r2["tel"] for r1, r2 in zip(first, recs)):
            raise RuntimeError(f"degraded seed {seed}: the replayed episode differs from the first run")
        pairs = _pairs_degraded(recs)
    else:
        raise ValueError(kind)
    lab = label(recs, rule, warmup)
    onset = onset_flags(np.asarray([window_violation(r["tel"], spec.a.slo_p99_ms, "v2") for r in recs]),
                        np.asarray([bool(r["tel"].get("phase_b", {}).get("active", False)) for r in recs]), picks)
    params = step_a_params()
    rows, arrays = [], {}
    for t, on in zip(picks, onset):
        current, cands, src, br = ctl.captured[t]
        scores = np.array([objective(spec, br[k], OBJ_H, params) for k in range(len(cands))])
        sid = f"{kind[0]}{seed}-{t}"
        rows.append({"sid": sid, "seed": seed, "kind": kind, "t": t, "split": split_of(seed),
                     "history": pairs[t - cfg.history + 1:t + 1], "known": a.known_of(spec), "current": current,
                     "candidates": cands, "cand_source": src,
                     "problem_now": bool(window_violation(recs[t]["tel"], spec.a.slo_p99_ms, "v2")),
                     "onset_within_h": on, "scores": scores.tolist(), "best": int(np.argmax(scores)),
                     "n_incidents": len(lab.incidents)})
        arrays[sid] = br
    return rows, arrays


# --------------------------------------------------------------------------- the bank

def _shard_paths(root: Path, kind: str, seed: int) -> tuple[Path, Path, Path]:
    d = root / "shards"
    return d / f"{kind}_{seed}.json", d / f"{kind}_{seed}.npz", d / f"{kind}_{seed}.done"


def make_bank(root: Path = BANK_DIR, normal_seeds=range(1100, 1140), degraded_seeds=range(3100, 3175),
              cfg: BankConfig = BankConfig(), log=print) -> Path:
    """Build every missing shard (a shard with its done marker is skipped), then merge them."""
    root = Path(root)
    (root / "shards").mkdir(parents=True, exist_ok=True)
    jobs = [("normal", s) for s in normal_seeds] + [("degraded", s) for s in degraded_seeds]
    for i, (kind, seed) in enumerate(jobs):
        js, npz, done = _shard_paths(root, kind, seed)
        if done.exists():
            continue
        t0 = time.time()
        rows, arrays = build_shard(kind, seed, cfg)
        js.write_text(json.dumps(rows))
        np.savez_compressed(npz, **arrays)
        done.write_text("ok\n")
        log(f"[{i + 1}/{len(jobs)}] {kind} {seed}: {len(rows)} states in {time.time() - t0:.1f} s")
    return merge_shards(root, jobs)


def merge_shards(root: Path, jobs: list[tuple[str, int]]) -> Path:
    import pandas as pd
    rows, arrays = [], {}
    for kind, seed in jobs:
        js, npz, done = _shard_paths(root, kind, seed)
        if not done.exists():
            continue
        rows += json.loads(js.read_text())
        with np.load(npz) as z:
            arrays.update({k: z[k] for k in z.files})
    df = pd.DataFrame([{k: (json.dumps(v) if k in ("history", "known", "current", "candidates", "cand_source",
                                                      "scores") else v) for k, v in r.items()} for r in rows])
    df.to_parquet(root / "states.parquet", index=False)
    np.savez_compressed(root / "branches.npz", **arrays)
    return root / "states.parquet"


def load_states(root: Path = BANK_DIR) -> list[State]:
    import pandas as pd
    root = Path(root)
    df = pd.read_parquet(root / "states.parquet")
    with np.load(root / "branches.npz") as z:
        arrays = {k: z[k] for k in z.files}
    out = []
    for r in df.to_dict("records"):
        out.append(State(sid=r["sid"], seed=int(r["seed"]), kind=r["kind"], t=int(r["t"]), split=r["split"],
                         history=[tuple(p) for p in json.loads(r["history"])], known=json.loads(r["known"]),
                         current=json.loads(r["current"]), candidates=json.loads(r["candidates"]),
                         cand_source=json.loads(r["cand_source"]), problem_now=bool(r["problem_now"]),
                         onset_within_h=bool(r["onset_within_h"]), scores=np.array(json.loads(r["scores"])),
                         best=int(r["best"]), branch=arrays[r["sid"]]))
    return out


# --------------------------------------------------------------------------- GRU baseline

_GRU = {}


def gru_future(state: State, candidate_idx: int, h: int) -> dict:
    """The GRU (`gru_mix_bounded`) rolled out for h windows with the candidate held, decoded to the bank's
    metric names (arrays of length h). The GRU was trained on normal scenarios only: `in_training_range` is
    False for degraded states (the numbers are still returned). a_late_new and a_slo_v2 are not predicted."""
    from pis.forecaster import load_world_model, rollout_batch
    from worldmodel.features import decode_state
    if "m" not in _GRU:
        _GRU["m"] = load_world_model()
    enc = rollout_batch(_GRU["m"], controller_history(state), [state.candidates[candidate_idx]], state.known, h)[0]
    dec = [decode_state(v) for v in enc]
    spec = spec_of(state)
    ws = spec.policy_period_s
    col = {m: np.array([d[k] for d in dec]) for m, k in (("a_p99_ms", "a.p99_ms"), ("a_queue_len", "a.queue_len"),
                                                         ("a_queue_work_ms", "a.queue_work_ms"),
                                                         ("b_rate", "b.rate"), ("c_work_core_ms", "c.work_core_ms"))}
    col["value_s"] = (spec.b.value_per_batch * col["b_rate"] * ws + spec.c.value_per_core_ms * col["c_work_core_ms"]) / ws
    col["in_training_range"] = state.kind == "normal"
    return col


# --------------------------------------------------------------------------- summary

def summary(states: list[State]) -> str:
    """Markdown summary: counts, positives, value spread across candidates, how often R6 greedy is best."""
    L = ["# State bank", "", "| kind | split | states | problem now | onset within H | R6 greedy best | "
         "keep-current best | mean score spread (max - min) | candidates filled by perturbation |",
         "|---|---|---|---|---|---|---|---|---|"]
    for kind in ("normal", "degraded"):
        for split in ("train", "test", "all"):
            ss = [s for s in states if s.kind == kind and (split == "all" or s.split == split)]
            if not ss:
                continue
            spread = np.mean([np.ptp(s.scores) for s in ss])
            pert = sum(src == "perturb" for s in ss for src in s.cand_source)
            greedy_best = np.mean([s.scores[0] >= s.scores[s.best] for s in ss])
            keep_best = np.mean([s.scores[-1] >= s.scores[s.best] for s in ss])
            L.append(f"| {kind} | {split} | {len(ss)} | {sum(s.problem_now for s in ss)} | "
                     f"{sum(s.onset_within_h for s in ss)} | {greedy_best:.2f} | {keep_best:.2f} | {spread:.3f} | "
                     f"{pert} |")
    L += ["", f"Objective: Step A's evaluator score at H = {OBJ_H} (value/s / 1000 - 40 x p99 overshoot - "
          "8 x A queued work), mean over branches. Ties count as best."]
    return "\n".join(L) + "\n"
