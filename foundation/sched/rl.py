"""Step 4: RL fine-tuning of the student with PPO.

    rollout   the student *samples* policies in the simulator; every decision is
              stored with its log-probability, the critic's value estimate and
              the reward of the window in which the policy was applied.
    GAE       turns rewards + value estimates into advantages: "how much better
              than expected was this decision?" (a variance-reduced Monte Carlo
              return, like a control variate).
    PPO       raises the log-probability of decisions with positive advantage,
              clipped so one update cannot move the policy far, plus a KL penalty
              that anchors the policy to the imitation model.

The action is the model's raw sampled answer: gate (keep/change) and, if
change, the CPU bits, share split and GPU owners. Repairing an invalid answer
into a valid policy is treated as part of the environment.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .config import Spec
from .controllers import isolated_policy
from .dataset import policy_dict
from .policy import policy_from_dict
from .randomize import known_params, random_spec
from .simulator import Simulator
from .student.data import X_KEYS, normalise_one
from .student.features import N_GPU, SHARE_COMBOS, encode, encode_target
from .student.model import build_policy_dict, load

STATE_KEYS = X_KEYS + ["cur_elig", "cur_share", "cur_gpu"]


# ------------------------------------------------------------------ reward
def reward(spec: Spec, tel: dict, lam: float, changed: bool = False,
           change_cost: float = 0.0) -> tuple[float, dict]:
    """Reward of one 500 ms window (in units of 1000 value/s).

        value_rate / 1000  -  lam * clip((p99 - SLO) / SLO, 0, 1)  -  change_cost * [policy changed]

    The simulator only charges migration cost for cpuset changes; `change_cost`
    makes every change (share-only ones too) cost something, so changes that don't
    pay for themselves (jitter) are discouraged.
    """
    value_rate = (spec.b.value_per_batch * tel["b"]["batches"]
                  + spec.c.value_per_core_ms * tel["c"]["work_core_ms"]) / tel["window_s"]
    over = float(np.clip((tel["a"]["p99_ms"] - spec.a.slo_p99_ms) / spec.a.slo_p99_ms, 0.0, 1.0))
    return value_rate / 1000.0 - lam * over - change_cost * changed, {"value_rate": value_rate,
                                              "slo_miss": tel["a"]["p99_ms"] > spec.a.slo_p99_ms}


# ------------------------------------------------------------------ acting
def sample_action(out: dict, rng: np.random.Generator) -> dict:
    """Draw every answer from the model's distributions (batch-of-1 output)."""
    out = {k: v.detach() for k, v in out.items()}
    p_change = float(torch.sigmoid(out["change"][0]))
    pe = torch.sigmoid(out["elig"][0]).numpy()
    ps = torch.softmax(out["share"][0], -1).numpy().astype(np.float64)
    pg = torch.softmax(out["gpu"][0], -1).numpy().astype(np.float64)
    return {"gate": int(rng.random() < p_change),
            "elig": (rng.random(pe.shape) < pe).astype(np.float32),
            "share": int(rng.choice(len(ps), p=ps / ps.sum())),
            "gpu": np.array([rng.choice(3, p=q / q.sum()) for q in pg], dtype=np.int64),
            "_pe": pe}


def greedy_action(out: dict) -> dict:
    out = {k: v.detach() for k, v in out.items()}
    return {"gate": int(torch.sigmoid(out["change"][0]) >= 0.5),
            "elig": (torch.sigmoid(out["elig"][0]).numpy() > 0.5).astype(np.float32),
            "share": int(out["share"][0].argmax()),
            "gpu": out["gpu"][0].argmax(-1).numpy().astype(np.int64),
            "_pe": torch.sigmoid(out["elig"][0]).numpy()}


def apply_action(action: dict, current: dict, repair: str = "model") -> dict:
    """Executed policy for a raw action. repair="fixed" makes it a function of
    (current policy, raw action) only; "model" (historical, R2-R5) also uses the
    network's CPU probabilities action["_pe"]."""
    if not action["gate"]:
        return {"workloads": {k: dict(v) for k, v in current["workloads"].items()}}
    cur_elig = encode_target(current)["elig"] if repair == "fixed" else None
    pol, _ = build_policy_dict(action["elig"] > 0.5, action["share"], action["gpu"],
                               action.get("_pe"), cur_elig, repair)
    return pol


def needs_repair(action: dict) -> bool:
    """True if the raw CPU answer is invalid (an unused CPU or a workload without CPU)."""
    e = np.asarray(action["elig"]) > 0.5
    return bool(action["gate"]) and (not e.any(axis=0).all() or not e.any(axis=1).all())


def log_prob(out: dict, act: dict) -> torch.Tensor:
    """log π(action | state) for a batch. act: gate (B,), elig (B,3,8), share (B,), gpu (B,2)."""
    f = nn.functional
    g = act["gate"].float()
    lp_gate = -f.binary_cross_entropy_with_logits(out["change"], g, reduction="none")
    lp_elig = -f.binary_cross_entropy_with_logits(out["elig"], act["elig"], reduction="none").sum((1, 2))
    lp_share = f.log_softmax(out["share"], -1).gather(1, act["share"][:, None]).squeeze(1)
    lp_gpu = f.log_softmax(out["gpu"], -1).gather(2, act["gpu"][..., None]).squeeze(-1).sum(1)
    return lp_gate + g * (lp_elig + lp_share + lp_gpu)


def entropy(out: dict) -> torch.Tensor:
    """Entropy of the gate + p(change) × entropy of the field answers (per state)."""
    def bern(logit):
        p = torch.sigmoid(logit)
        return nn.functional.binary_cross_entropy_with_logits(logit, p, reduction="none")
    def cat(logits):
        lp = nn.functional.log_softmax(logits, -1)
        return -(lp.exp() * lp).sum(-1)
    fields = bern(out["elig"]).sum((1, 2)) + cat(out["share"]) + cat(out["gpu"]).sum(1)
    return bern(out["change"]) + torch.sigmoid(out["change"]) * fields


# ------------------------------------------------------------------ rollout
def run_episode(job: dict) -> dict:
    """One randomised machine, `duration` seconds, the model sampling every 500 ms.
    Runs in a worker process; loads the weights from job["model_path"]."""
    torch.set_num_threads(1)
    model, norm, _ = load(job["model_path"])
    model.eval()
    run_id = job["run_id"]
    rng = np.random.default_rng(job.get("action_seed", 5_000_000 + run_id))
    spec = random_spec(np.random.default_rng(10_000 + run_id))
    sim = Simulator(spec, seed=run_id, duration_s=job["duration"])
    known = known_params(spec)
    cur = policy_dict(isolated_policy())
    history: list[float] = []
    steps = {k: [] for k in STATE_KEYS + ["gate", "elig_a", "share_a", "gpu_a", "logp", "value"]}
    rewards, value_rates, misses, changes, repairs = [], [], [], 0, 0
    tel = sim.run_window(policy_from_dict(cur))
    while True:
        x = encode(tel, cur, known, history)
        history.append(tel["a"]["rate"])
        xb = normalise_one(x, norm, cur)
        with torch.no_grad():
            out = model(xb)
        act = greedy_action(out) if job.get("greedy") else sample_action(out, rng)
        at = {"gate": torch.tensor([act["gate"]]), "elig": torch.from_numpy(act["elig"][None]),
              "share": torch.tensor([act["share"]]), "gpu": torch.from_numpy(act["gpu"][None])}
        with torch.no_grad():
            lp = float(log_prob(out, at)[0])
        for k in STATE_KEYS:
            steps[k].append(xb[k][0].numpy())
        steps["gate"].append(act["gate"])
        steps["elig_a"].append(act["elig"])
        steps["share_a"].append(act["share"])
        steps["gpu_a"].append(act["gpu"])
        steps["logp"].append(lp)
        steps["value"].append(float(out["value"][0]) if "value" in out else 0.0)
        if sim.done():
            break                                   # last state only bootstraps the value
        repairs += needs_repair(act)
        new = apply_action(act, cur, job.get("repair", "model"))
        changed = new["workloads"] != cur["workloads"]
        changes += changed
        cur = new
        tel = sim.run_window(policy_from_dict(cur))
        r, info = reward(spec, tel, job["lam"], changed, job.get("change_cost", 0.0))
        rewards.append(r)
        value_rates.append(info["value_rate"])
        misses.append(info["slo_miss"])
    ep = {k: np.stack(v) if isinstance(v[0], np.ndarray) else np.array(v) for k, v in steps.items()}
    ep["reward"] = np.array(rewards, dtype=np.float32)
    ep["stats"] = {"run_id": run_id, "return": float(np.sum(rewards)),
                   "value_per_s": float(np.mean(value_rates)),
                   "slo_violation_pct": 100 * float(np.mean(misses)), "policy_changes": changes,
                   "repairs": repairs}
    return ep


# ------------------------------------------------------------------ advantages
def gae(rewards: np.ndarray, values: np.ndarray, gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """rewards (T,), values (T+1,) incl. the bootstrap value of the final state.
    Episodes are truncated (the machine keeps running), so the last value bootstraps."""
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + values[:T]


def build_batch(episodes: list[dict], gamma: float, lam: float) -> dict:
    cols = {k: [] for k in STATE_KEYS + ["gate", "elig_a", "share_a", "gpu_a", "logp", "adv", "ret"]}
    for ep in episodes:
        T = len(ep["reward"])
        adv, ret = gae(ep["reward"], ep["value"], gamma, lam)
        for k in STATE_KEYS + ["gate", "elig_a", "share_a", "gpu_a", "logp"]:
            cols[k].append(ep[k][:T])
        cols["adv"].append(adv)
        cols["ret"].append(ret)
    return {k: np.concatenate(v) for k, v in cols.items()}


def to_tensors(batch: dict, idx: np.ndarray) -> tuple[dict, dict, dict]:
    x = {k: torch.from_numpy(batch[k][idx]) for k in STATE_KEYS}
    x["cur_share"] = x["cur_share"].long()
    x["cur_gpu"] = x["cur_gpu"].long()
    act = {"gate": torch.from_numpy(batch["gate"][idx]).long(),
           "elig": torch.from_numpy(batch["elig_a"][idx]).float(),
           "share": torch.from_numpy(batch["share_a"][idx]).long(),
           "gpu": torch.from_numpy(batch["gpu_a"][idx]).long()}
    tgt = {k: torch.from_numpy(batch[k][idx]).float() for k in ("logp", "adv", "ret")}
    return x, act, tgt


# ------------------------------------------------------------------ PPO update
def ppo_update(model, ref_model, opt, batch: dict, *, epochs: int = 4, minibatch: int = 512,
               clip: float = 0.1, vf_coef: float = 0.5, kl_coef: float = 0.05, ent_coef: float = 0.0,
               critic_only: bool = False, rng: np.random.Generator | None = None,
               kl_mode: str = "k3") -> dict:
    """One PPO update on a batch of rollouts. critic_only: train just the value head.

    kl_mode: the regulariser toward the reference (anchor) model.
      "k3"    (historical, R2-R5): mean of r - 1 - log r, r = π_ref(a)/π(a), on the
              stored actions. Those were sampled from the rollout policy, not the
              current one, and as a loss its gradient is that of KL(π_ref || π), the
              reverse direction from what it estimates. Kept for reproducibility.
      "exact" KL(π || π_ref) computed exactly per state (exact_kl).
    Both are logged ("kl_ref_k3", "kl_ref_exact"); "kl_ref" is the one optimised.
    "approx_kl" is the separate PPO diagnostic: drift from the rollout policy.
    """
    rng = rng or np.random.default_rng(0)
    model.eval()                      # no dropout: rollout and update see the same function
    n = len(batch["adv"])
    a = batch["adv"]
    batch = {**batch, "adv": ((a - a.mean()) / (a.std() + 1e-8)).astype(np.float32)}
    stats = {k: [] for k in ("pi_loss", "v_loss", "kl_ref", "kl_ref_k3", "kl_ref_exact",
                             "clip_frac", "entropy", "approx_kl")}
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, minibatch):
            idx = perm[s:s + minibatch]
            x, act, tgt = to_tensors(batch, idx)
            out = model(x)
            ret_n = (tgt["ret"] - model.ret_mu) / model.ret_sigma
            v_loss = ((out["value_raw"] - ret_n) ** 2).mean()
            if critic_only:
                loss = v_loss
                pi_loss = kl = kl_k3 = kl_ex = ent = approx_kl = torch.zeros(())
                cf = 0.0
            else:
                lp = log_prob(out, act)
                ratio = torch.exp(lp - tgt["logp"])
                surr = torch.min(ratio * tgt["adv"], torch.clamp(ratio, 1 - clip, 1 + clip) * tgt["adv"])
                pi_loss = -surr.mean()
                with torch.no_grad():
                    ref_out = ref_model(x)
                    lp_ref = log_prob(ref_out, act)
                log_r = lp_ref - lp
                kl_k3 = (torch.exp(log_r) - 1 - log_r).mean()
                kl_ex = exact_kl(out, ref_out).mean()
                kl = kl_ex if kl_mode == "exact" else kl_k3
                ent = entropy(out).mean()
                loss = pi_loss + vf_coef * v_loss + kl_coef * kl - ent_coef * ent
                approx_kl = (tgt["logp"] - lp).mean()
                cf = float(((ratio - 1).abs() > clip).float().mean())
            opt.zero_grad()
            loss.backward()
            # clip policy and critic separately: a large value error must not shrink
            # the policy step (and critic gradients never reach the policy anyway)
            torch.nn.utils.clip_grad_norm_([p for n_, p in model.named_parameters()
                                            if not n_.startswith("value_head")], 0.5)
            torch.nn.utils.clip_grad_norm_(model.value_head.parameters(), 1.0)
            opt.step()
            stats["pi_loss"].append(float(pi_loss.detach()))
            stats["v_loss"].append(float(v_loss.detach()))
            stats["kl_ref"].append(float(kl.detach()))
            stats["kl_ref_k3"].append(float(kl_k3.detach()))
            stats["kl_ref_exact"].append(float(kl_ex.detach()))
            stats["clip_frac"].append(cf)
            stats["entropy"].append(float(ent.detach()))
            stats["approx_kl"].append(float(approx_kl.detach()))
    return {k: float(np.mean(v)) for k, v in stats.items()}


def exact_kl(out: dict, ref: dict) -> torch.Tensor:
    """Exact KL(π || π_ref) of the per-state action distributions, (B,).

    The action is "keep", or "change" followed by independent field answers, so
        KL = KL(gate || gate_ref) + π(change) · [ Σ_bits KL(Bern) + KL(split) + Σ_gpus KL(owner) ]
    Computed in log space (logsigmoid / log_softmax): no log(0), and its gradient is
    the gradient of the true KL, unlike the sampled k3 estimate.
    """
    f = nn.functional

    def bern_kl(lp, lq):                 # logits of p and q
        p1, lp1, lp0 = torch.sigmoid(lp), f.logsigmoid(lp), f.logsigmoid(-lp)
        lq1, lq0 = f.logsigmoid(lq), f.logsigmoid(-lq)
        return p1 * (lp1 - lq1) + (1 - p1) * (lp0 - lq0)

    def cat_kl(lp, lq):
        a, b = f.log_softmax(lp, -1), f.log_softmax(lq, -1)
        return (a.exp() * (a - b)).sum(-1)

    fields = (bern_kl(out["elig"], ref["elig"]).sum((1, 2)) + cat_kl(out["share"], ref["share"])
              + cat_kl(out["gpu"], ref["gpu"]).sum(1))
    return bern_kl(out["change"], ref["change"]) + torch.sigmoid(out["change"]) * fields


def explained_variance(values: np.ndarray, returns: np.ndarray) -> float:
    """1 = the critic predicts returns perfectly, 0 = no better than a constant."""
    var = returns.var()
    return float(1 - (returns - values).var() / var) if var > 0 else 0.0


__all__ = ["reward", "sample_action", "greedy_action", "apply_action", "log_prob", "entropy",
           "run_episode", "gae", "build_batch", "ppo_update", "explained_variance", "exact_kl",
           "needs_repair",
           "SHARE_COMBOS", "N_GPU"]
