"""The student: a small set transformer with Jev-style typed answer heads.

    tokens (14)  ──►  per-type linear projection  ──►  transformer encoder  ──►  heads

Heads = the questions the student answers, each as a probability distribution:

  elig   noul   per (workload, CPU)  "may w run on CPU k?"      sigmoid
  share  choice one of the splits     "how to split CPU weight?" softmax
  gpu    choice per GPU              "who owns GPU g?" none/B/C softmax
  change noul   once                 "should the policy change now?" sigmoid  (gate=True)

With the gate the model answers in two steps, like the teacher behaves:
first "change or keep?", and only if "change", the field heads say *what*
the new policy is. The field heads are trained only on windows where the
teacher did change something, so they learn P(new policy | a change happens)
and are no longer pulled towards "keep everything" by the 75 % of windows in
which nothing changes.

The policy is decoded from those distributions (argmax / threshold, then
repaired so it is always valid). The probabilities themselves are kept: they
are the model's confidence, and calibration (is "80 %" right 80 % of the
time?) is part of the evaluation.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .features import (D_CPU, D_GLOBAL, D_GPU, D_WORK, N_CPU, N_GPU, N_W, SHARE_COMBOS,
                       SHARE_STEP, WNAMES)


class Student(nn.Module):
    def __init__(self, d: int = 64, layers: int = 3, heads: int = 4, dropout: float = 0.0,
                 gate: bool = True, critic: bool = False):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, heads=heads, dropout=dropout, gate=gate, critic=critic)
        # one projection per token type ("tok_" prefix: "cpu" is a reserved Module name)
        self.proj = nn.ModuleDict({
            "tok_global": nn.Linear(D_GLOBAL, d), "tok_work": nn.Linear(D_WORK, d),
            "tok_cpu": nn.Linear(D_CPU, d), "tok_gpu": nn.Linear(D_GPU, d)})
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=4 * d, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.elig_head = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.share_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, len(SHARE_COMBOS)))
        self.gpu_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 3))
        if gate:
            self.change_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        if critic:   # RL: "how much future reward from this state?" (step 4)
            self.value_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
            # the head predicts normalised returns; these map them back to reward units
            self.register_buffer("ret_mu", torch.tensor(0.0))
            self.register_buffer("ret_sigma", torch.tensor(1.0))
        # "Keep the current policy" prior: the teacher keeps most of its policy most
        # of the time, so the current answer gets a learnable head start and the
        # network only has to learn *when and how to change it*.
        self.keep_elig = nn.Parameter(torch.tensor(3.0))
        self.keep_share = nn.Parameter(torch.tensor(3.0))
        self.keep_gpu = nn.Parameter(torch.tensor(3.0))

    def forward(self, x: dict) -> dict:
        """x: dict of tensors global (B,Dg), work (B,3,Dw), cpu (B,8,Dc), gpu (B,2,Dgpu)."""
        tok = torch.cat([
            self.proj["tok_global"](x["global"]).unsqueeze(1),
            self.proj["tok_work"](x["work"]),
            self.proj["tok_cpu"](x["cpu"]),
            self.proj["tok_gpu"](x["gpu"]),
        ], dim=1)                                           # (B, 14, d)
        h = self.norm(self.encoder(tok))
        hg = h[:, 0]
        hw = h[:, 1:1 + N_W]                                # (B, 3, d)
        hc = h[:, 1 + N_W:1 + N_W + N_CPU]                  # (B, 8, d)
        hgpu = h[:, 1 + N_W + N_CPU:]                       # (B, 2, d)
        pooled = h.mean(dim=1)

        # pair (workload, CPU) representations -> one logit each
        a = hw.unsqueeze(2).expand(-1, -1, N_CPU, -1)
        b = hc.unsqueeze(1).expand(-1, N_W, -1, -1)
        elig = self.elig_head(torch.cat([a, b, a * b], dim=-1)).squeeze(-1)    # (B, 3, 8)
        share = self.share_head(torch.cat([hg, pooled], dim=-1))             # (B, n_splits)
        gpu = self.gpu_head(torch.cat([hgpu, pooled.unsqueeze(1).expand(-1, N_GPU, -1)], dim=-1))
        if "cur_elig" in x:                                  # skip connection to current policy
            elig = elig + self.keep_elig * (2 * x["cur_elig"] - 1)
            share = share + self.keep_share * nn.functional.one_hot(x["cur_share"], len(SHARE_COMBOS))
            gpu = gpu + self.keep_gpu * nn.functional.one_hot(x["cur_gpu"], 3)
        out = {"elig": elig, "share": share, "gpu": gpu}
        if self.cfg.get("gate"):
            out["change"] = self.change_head(torch.cat([hg, pooled], dim=-1)).squeeze(-1)   # (B,)
        if self.cfg.get("critic"):
            # detached: the critic reads the policy's features but never changes them
            v = self.value_head(torch.cat([hg, pooled], dim=-1).detach()).squeeze(-1)    # (B,)
            out["value_raw"] = v
            out["value"] = v * self.ret_sigma + self.ret_mu
        return out


def loss_fn(out: dict, y: dict) -> tuple[torch.Tensor, dict]:
    """Without a gate: field losses on every window.
    With a gate: gate loss on every window, field losses only where the teacher changed."""
    f = nn.functional
    l_e = f.binary_cross_entropy_with_logits(out["elig"], y["elig"], reduction="none").mean(dim=(1, 2))
    l_s = f.cross_entropy(out["share"], y["share"], reduction="none")
    l_g = f.cross_entropy(out["gpu"].reshape(-1, 3), y["gpu"].reshape(-1), reduction="none")
    l_g = l_g.reshape(-1, out["gpu"].shape[1]).mean(dim=1)
    if "change" in out:
        w = y["change"]
        denom = w.sum().clamp(min=1.0)
        l_e, l_s, l_g = [(l * w).sum() / denom for l in (l_e, l_s, l_g)]
        l_c = f.binary_cross_entropy_with_logits(out["change"], y["change"])
    else:
        l_e, l_s, l_g = l_e.mean(), l_s.mean(), l_g.mean()
        l_c = torch.zeros(())
    total = l_e + l_s + l_g + l_c
    return total, {"elig": l_e.item(), "share": l_s.item(), "gpu": l_g.item(), "change": l_c.item()}


def platt(conf, ab):
    """Recalibrate a probability: sigmoid(a * logit(p) + b). ab=None -> unchanged."""
    if ab is None:
        return conf
    c = np.clip(conf, 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-(ab[0] * np.log(c / (1 - c)) + ab[1])))


# ------------------------------------------------------------------ decoding
REPAIR_MODES = ("model", "fixed")


def repair_elig(elig: np.ndarray, pe: np.ndarray | None = None, current_elig: np.ndarray | None = None,
                mode: str = "model") -> np.ndarray:
    """Make a raw CPU answer valid: every CPU usable by someone, every workload has a CPU.

    model (historical; every result up to R5): fill gaps with the model's most likely
        choice (`pe`). The executed policy then depends on the network's probabilities,
        not only on the raw action, which RL's log-prob does not account for.
    fixed: a deterministic function of the state and the raw action only.
        1. A workload with no CPU keeps its current cpuset (`current_elig`; always valid).
        2. A CPU nobody may use goes to C (best-effort work absorbs spare CPUs).
    """
    elig = np.array(elig, dtype=bool)
    if mode == "model":
        for k in range(N_CPU):
            if not elig[:, k].any():
                elig[np.argmax(pe[:, k]), k] = True
        for w in range(N_W):
            if not elig[w].any():
                elig[w, np.argmax(pe[w])] = True
        return elig
    if mode != "fixed":
        raise ValueError(mode)
    for w in range(N_W):
        if not elig[w].any():
            if current_elig is not None and np.asarray(current_elig[w]).any():
                elig[w] = np.asarray(current_elig[w]) > 0.5
            else:
                elig[w, 0 if w == 0 else N_CPU - 1] = True
    for k in range(N_CPU):
        if not elig[:, k].any():
            elig[N_W - 1, k] = True
    return elig


def build_policy_dict(elig: np.ndarray, combo_i: int, owner, pe: np.ndarray | None = None,
                      current_elig: np.ndarray | None = None, repair: str = "model"
                      ) -> tuple[dict, np.ndarray]:
    """Field answers -> a valid policy dict (see repair_elig for the repair rule)."""
    elig = repair_elig(elig, pe, current_elig, repair)
    combo = SHARE_COMBOS[int(combo_i)]
    workloads = {}
    classes = ["critical", "batch", "best_effort"]
    for w, name in enumerate(WNAMES):
        cpus = [int(k) for k in np.flatnonzero(elig[w])]
        workloads[name] = {
            "preferred_cpus": [] if len(cpus) == N_CPU else cpus,
            "cpu_share": combo[w] * SHARE_STEP,
            "latency_class": classes[w],
            "gpus": [g for g in range(N_GPU) if owner[g] == w] if w else [],
        }
    return {"workloads": workloads}, elig


def decode(out: dict, i: int = 0, current: dict | None = None,
           calib: tuple | None = None, rng: np.random.Generator | None = None,
           margin: float | dict = 0.0, repair: str = "model", midpoint: float = 0.0
           ) -> tuple[dict, dict]:
    """Model output (one sample) -> a valid policy dict + confidences.

    current: the running policy dict. With a gate, "keep" returns it unchanged.
    calib:   Platt (a, b) for the whole-policy confidence, fitted on validation runs.
    rng:     None = greedy (most likely answer). A generator = *sample* every answer
             from its distribution (what RL explores with).
    margin:  greedy only: hysteresis. Keep the current answer of a field unless the
             best alternative is more likely by more than the margin (share split, GPU
             owner) or a CPU bit's probability is outside 0.5 ± margin/2. A float applies
             to all three fields; a dict {"share", "elig", "gpu"} sets them separately.
    repair:  "model" (historical) or "fixed"; see repair_elig.
    midpoint: greedy only, experiment: if the best share split and a neighbouring
             10 %-grid split are within `midpoint` probability, emit the 5 % split
             between them instead (tests the "flip-flop = in-between split" hypothesis).
    """
    if not isinstance(margin, dict):
        margin = {"share": margin, "elig": margin, "gpu": margin}
    p_change = float(torch.sigmoid(out["change"][i])) if "change" in out else None
    keep = None
    if p_change is not None and current is not None:
        keep = (rng.random() >= p_change) if rng is not None else (p_change < 0.5)
    if keep:
        raw = 1 - p_change
        conf = {"change": p_change, "policy_raw": raw, "policy": float(platt(raw, calib))}
        return {"workloads": {k: dict(v) for k, v in current["workloads"].items()}}, conf
    pe = torch.sigmoid(out["elig"][i]).detach().cpu().numpy()          # (3, 8)
    ps = torch.softmax(out["share"][i], -1).detach().cpu().numpy()    # (n_splits,)
    pg = torch.softmax(out["gpu"][i], -1).detach().cpu().numpy()      # (2, 3)

    if rng is None:
        elig = pe > 0.5
        combo_i = int(np.argmax(ps))
        owner = pg.argmax(-1)
        if midpoint > 0:
            combo_i = _midpoint_split(ps, combo_i, midpoint)
        if current is not None and any(v > 0 for v in margin.values()):
            from .features import encode_target
            cur = encode_target(current)
            if margin["share"] > 0 and ps[int(cur["share"])] >= ps[combo_i] - margin["share"]:
                combo_i = int(cur["share"])
            for g in range(N_GPU):
                c = int(cur["gpu"][g])
                if margin["gpu"] > 0 and pg[g, c] >= pg[g, owner[g]] - margin["gpu"]:
                    owner[g] = c
            if margin["elig"] > 0:
                unsure = np.abs(pe - 0.5) <= margin["elig"] / 2
                elig = np.where(unsure, np.asarray(cur["elig"]) > 0.5, elig)
    else:
        elig = rng.random(pe.shape) < pe
        combo_i = int(rng.choice(len(ps), p=ps / ps.sum()))
        owner = np.array([rng.choice(3, p=q / q.sum()) for q in pg])
    raw_elig = np.array(elig, dtype=bool)
    cur_elig = None
    if repair == "fixed" and current is not None:
        from .features import encode_target
        cur_elig = encode_target(current)["elig"]
    policy, elig = build_policy_dict(raw_elig, combo_i, owner, pe, cur_elig, repair)
    workloads = policy["workloads"]
    # Confidence of each answer = probability of the chosen option.
    conf_elig = np.where(elig, pe, 1 - pe)
    p_own = pg[np.arange(N_GPU), owner]
    conf = {
        "elig_min": float(conf_elig.min()),
        "share": float(ps[combo_i]),
        "gpu_min": float(p_own.min()),
        "repaired": float((elig != raw_elig).any()),
    }
    raw = float(np.prod(conf_elig) * ps[combo_i] * np.prod(p_own))
    if p_change is not None:
        raw *= p_change
        conf["change"] = p_change
    conf["policy_raw"] = raw
    conf["policy"] = float(platt(raw, calib))
    return {"workloads": workloads}, conf


def save(model: Student, norm: dict, path: str, meta: dict | None = None) -> None:
    torch.save({"state": model.state_dict(), "cfg": model.cfg, "norm": norm, "meta": meta or {}}, path)


def _midpoint_split(ps: np.ndarray, best: int, tol: float) -> int:
    """If `best` and a 10 %-grid neighbour (one step of 10 % moved between two
    workloads) are within `tol` probability, return the 5 % split between them."""
    c = SHARE_COMBOS[best]
    step = 10 // SHARE_STEP
    if step < 2 or any(x % step for x in c):
        return best
    from .features import COMBO_INDEX
    cands = []
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            n = list(c)
            n[i] += step
            n[j] -= step
            if tuple(n) in COMBO_INDEX:
                cands.append((ps[COMBO_INDEX[tuple(n)]], tuple(n)))
    if not cands:
        return best
    p2, n = max(cands)
    if ps[best] - p2 > tol:
        return best
    mid = tuple((a + b) // 2 for a, b in zip(c, n))
    return COMBO_INDEX.get(mid, best)


NEW_SPLIT_OFFSET = 1.0     # an in-between split starts this many logits below its neighbours' mean


def expand_share_head(state: dict, offset: float = NEW_SPLIT_OFFSET) -> dict:
    """Convert a 10 %-grid checkpoint (36 splits) to the current grid.

    Old splits keep their weights. A new in-between split (two components off the
    10 % grid) gets the mean of its two 10 %-grid neighbours' output weights, and
    its bias lowered by `offset`. Its logit is then (mean of neighbours) - offset,
    which is below the larger neighbour, so the greedy answer of the old model
    never changes; sampling still puts some probability on the new splits.
    """
    from .features import share_combos
    w, b = state["share_head.2.weight"], state["share_head.2.bias"]
    old = share_combos(10)
    if w.shape[0] != len(old) or SHARE_STEP == 10:
        return state
    r = 10 // SHARE_STEP
    old_idx = {tuple(x * r for x in c): i for i, c in enumerate(old)}
    W = torch.empty(len(SHARE_COMBOS), w.shape[1])
    B = torch.empty(len(SHARE_COMBOS))
    for j, c in enumerate(SHARE_COMBOS):
        if c in old_idx:
            W[j], B[j] = w[old_idx[c]], b[old_idx[c]]
            continue
        odd = [k for k in range(3) if c[k] % r]
        nb = []
        for up, down in ((odd[0], odd[1]), (odd[1], odd[0])):
            n = list(c)
            n[up] += 1
            n[down] -= 1
            if tuple(n) in old_idx:
                nb.append(old_idx[tuple(n)])
        W[j] = w[nb].mean(0)
        B[j] = b[nb].mean() - offset
    return {**state, "share_head.2.weight": W, "share_head.2.bias": B}


def load(path: str, add_critic: bool = False) -> tuple[Student, dict, dict]:
    """add_critic: attach a fresh (untrained) value head to an imitation model, for RL.
    10 %-grid checkpoints are converted to the current share grid on load."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ck["state"] = expand_share_head(ck["state"])
    cfg = {"gate": False, **ck["cfg"]}                  # v1 checkpoints have no gate
    if add_critic:
        cfg["critic"] = True
    m = Student(**cfg)
    missing, unexpected = m.load_state_dict(ck["state"], strict=False)
    assert not unexpected and all(k.startswith(("value_head", "ret_")) for k in missing), \
        (missing, unexpected)
    m.eval()
    return m, ck["norm"], ck.get("meta", {})
