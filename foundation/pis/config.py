"""Locations of the copied foundation code and checkpoints, and import setup.

In the original project the simulator (`sim`), the RL scheduler (`sched`) and the world model
(`worldmodel`) lived in sibling repositories. In this repo they are copied into `foundation/`, and the
checkpoints they used are in `checkpoints/`. Only this resolution changed; the callers are the same.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from pis.privacy import scrub

FOUNDATION = Path(__file__).resolve().parents[1]
REPO = FOUNDATION.parent

_DEFAULTS = {
    "sched": ("SCHED_REPO", FOUNDATION),
    "worldmodel": ("WORLDMODEL_REPO", FOUNDATION),
    "checkpoints": ("S1_CHECKPOINTS", REPO / "checkpoints"),
}

# Checkpoint references used by the foundation code -> file name in checkpoints/.
_CHECKPOINTS = {
    "sched:models/rl_r6/final.pt": "rl_r6.pt",
    "worldmodel:models/gru_mix_bounded.pt": "gru_mix_bounded.pt",
    "models/ens_1.pt": "ens_1.pt",
    "models/ens_2.pt": "ens_2.pt",
    "models/ens_3.pt": "ens_3.pt",
    "models/ens_4.pt": "ens_4.pt",
}


def sibling_paths() -> dict[str, Path]:
    """Where `sched`, `worldmodel` (both: foundation/) and the checkpoints live; environment first."""
    return {k: Path(os.environ.get(env, default)) for k, (env, default) in _DEFAULTS.items()}


def setup_imports() -> None:
    """Put foundation/ on sys.path (idempotent)."""
    paths = sibling_paths()
    for key in ("sched", "worldmodel"):
        root = paths[key]
        if not root.is_dir():
            raise FileNotFoundError(
                f"foundation code for '{key}' not found at '{scrub(str(root))}' (set {_DEFAULTS[key][0]})"
            )
        resolved = str(root.resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)


def resolve(ref: str) -> Path:
    """A foundation path reference -> a path in this repo.

    Known checkpoint references ('sched:models/rl_r6/final.pt', 'worldmodel:models/gru_mix_bounded.pt',
    'models/ens_1.pt', ...) -> checkpoints/<file>; 'checkpoints:x' -> checkpoints/x; 'local:x' or 'x' -> x here.
    """
    if ref in _CHECKPOINTS:
        return sibling_paths()["checkpoints"] / _CHECKPOINTS[ref]
    key, sep, rest = ref.partition(":")
    if sep and key in _DEFAULTS:
        return sibling_paths()[key] / rest
    return Path(rest if sep and key == "local" else ref)
