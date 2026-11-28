"""Named controller configurations, including the validated reference.

The reference was chosen by the frozen final evaluation on reserved seeds 1000-1099
(docs/final_evaluation_protocol.md, results/final/report.md): R6 met the
pre-specified replacement criterion against R3.

Training repair and evaluation decoder are separate settings:

- R6 was *trained* with deterministic ("fixed") action repair (--repair fixed).
- R6 was *validated* with the historical greedy decoder: greedy answer, then the
  historical model-probability repair (repair="model"), no hysteresis, no midpoint.

The validated reference is the second one. It is a deliberate, explicit override of
the training setting, not something inferred from it; evaluating R6 with fixed repair
is a different (unvalidated) configuration. The controller strings below spell the
repair out ("student_model@...") so the choice is visible in every result file.
"""
from __future__ import annotations

import hashlib

R6_REFERENCE = {
    "name": "r6_reference",
    "checkpoint": "models/rl_r6/final.pt",
    "sha256": "ca02c87cf70d40a735b698cb5561c20b2816864349de33bf04d6824c0c2247fd",
    "controller": "student_model@models/rl_r6/final.pt",
    "decoder": {"mode": "greedy", "repair": "model", "margin": 0.0, "midpoint": 0.0},
    "training_repair": "fixed",
    "validated_by": "results/final/report.md (seeds 1000-1099, 2026-11-13)",
}

R3_PREVIOUS_REFERENCE = {
    "name": "r3_previous_reference",
    "checkpoint": "models/rl_r3/final.pt",
    "sha256": "e0cb957b8dc293defbdc5cbe043f02f8b60069c267b239d07a3cb28b3892ed21",
    "controller": "student_model@models/rl_r3/final.pt",
    "decoder": {"mode": "greedy", "repair": "model", "margin": 0.0, "midpoint": 0.0},
    "training_repair": "model (implicit: pre-audit RL code had only this repair)",
    "validated_by": "previous reference; replaced by R6 in the final evaluation",
}

NAMED_CONFIGS = {c["name"]: c for c in (R6_REFERENCE, R3_PREVIOUS_REFERENCE)}

# Seeds used by the frozen final evaluation. Never use them for tuning or model selection.
FINAL_EVAL_SEEDS = range(1000, 1100)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expand(name: str, check_hash: bool = True) -> str:
    """Named configuration -> explicit controller string; other names pass through.
    Verifies the checkpoint hash so a named config cannot silently use other weights."""
    cfg = NAMED_CONFIGS.get(name)
    if cfg is None:
        return name
    if check_hash:
        got = sha256(cfg["checkpoint"])
        if got != cfg["sha256"]:
            raise SystemExit(f"{name}: {cfg['checkpoint']} has sha256 {got}, expected {cfg['sha256']}")
    return cfg["controller"]


def training_repair(meta: dict) -> str:
    """The action repair a checkpoint was trained with, as far as its metadata says."""
    rl = meta.get("rl_args")
    if rl is None:
        return "none (imitation learning; no action repair in training)"
    if rl.get("repair"):
        return rl["repair"]
    return "model (implicit: pre-audit RL code had only this repair)"
