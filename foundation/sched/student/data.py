"""Load teacher demonstrations into arrays, split by run, normalise.

Split by *run*, never by record: records of one run are strongly correlated
(consecutive windows of the same machine), so a random record split would
leak and make validation look better than it is.
  run_id % 10 == 8  -> validation
  run_id % 10 == 9  -> test
  otherwise         -> train
"""
from __future__ import annotations

import glob
import gzip
import json
import os

import numpy as np
import torch

from . import features as F
from .features import encode, encode_target

# Bump when the meaning of cached arrays changes (encoding, targets, columns).
CACHE_SCHEMA = 2


def cache_meta(files: list[str]) -> dict:
    """Everything a cached array's meaning depends on. A cache is used only if its
    stored meta equals this exactly (same files, split grid, feature layout)."""
    return {
        "schema": CACHE_SCHEMA,
        "share_step": F.SHARE_STEP,
        "share_combos": [list(c) for c in F.SHARE_COMBOS],
        "dims": {"global": F.D_GLOBAL, "work": F.D_WORK, "cpu": F.D_CPU, "gpu": F.D_GPU},
        "files": [[os.path.basename(f), os.path.getsize(f), os.stat(f).st_mtime_ns] for f in files],
    }


def cache_path(path: str, meta: dict) -> str:
    import hashlib
    h = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:12]
    return os.path.join(path, f"cache_v{CACHE_SCHEMA}_{h}.npz")

X_KEYS = ["global", "work", "cpu", "gpu"]
Y_KEYS = ["elig", "share", "gpu_y"]
# The currently running policy in target form: the "just copy the input" baseline.
CUR_KEYS = ["cur_elig", "cur_share", "cur_gpu"]


def load_dir(path: str, use_cache: bool = True) -> dict:
    files = sorted(glob.glob(os.path.join(path, "run_*.jsonl.gz")))
    meta = cache_meta(files)
    cache = cache_path(path, meta)
    # Old caches (cache_<n>.npz, before schema 2) are named only by the number of files
    # and hold split indices of whatever grid was current; they are never read.
    if use_cache and os.path.exists(cache):
        d = dict(np.load(cache))
        if json.loads(str(d.pop("_meta", "null"))) == meta:
            return d
        print(f"warning: {cache} does not match the current schema; rebuilding")
    cols = {k: [] for k in X_KEYS + Y_KEYS + CUR_KEYS + ["run", "t", "explored"]}
    skipped = 0
    for f in files:
        with gzip.open(f, "rt") as fh:
            lines = [json.loads(l) for l in fh]
        history: list[float] = []
        for r in lines:
            if r.get("header"):
                continue
            inp = r["input"]
            y = encode_target(r["target"])
            cur = encode_target(inp["current_policy"])
            x = encode(inp["telemetry"], inp["current_policy"], inp["known"], history)
            history.append(inp["telemetry"]["a"]["rate"])
            if y is None or cur is None:
                skipped += 1
                continue
            cols["cur_elig"].append(cur["elig"])
            cols["cur_share"].append(cur["share"])
            cols["cur_gpu"].append(cur["gpu"])
            for k in X_KEYS:
                cols[k].append(x[k])
            cols["elig"].append(y["elig"])
            cols["share"].append(y["share"])
            cols["gpu_y"].append(y["gpu"])
            cols["run"].append(r["run"])
            cols["t"].append(r["t"])
            cols["explored"].append(r["explored"])
    data = {k: np.stack(v) if k in X_KEYS + ["elig", "gpu_y", "cur_elig", "cur_gpu"] else np.array(v)
            for k, v in cols.items()}
    data["skipped"] = np.array(skipped)
    if use_cache:
        np.savez_compressed(cache, _meta=np.array(json.dumps(meta)), **data)
    return data


def load_dirs(paths: str, use_cache: bool = True) -> dict:
    """Comma-separated directories (e.g. teacher data + DAgger rounds), concatenated."""
    parts = [load_dir(p.strip(), use_cache) for p in paths.split(",") if p.strip()]
    if len(parts) == 1:
        return parts[0]
    out = {k: np.concatenate([d[k] for d in parts]) for k in parts[0] if k != "skipped"}
    out["skipped"] = np.array(sum(int(d["skipped"]) for d in parts))
    return out


def changed_mask(data: dict, idx: np.ndarray) -> np.ndarray:
    """True where the teacher's answer differs from the running policy (copying is wrong)."""
    same = ((data["cur_elig"][idx] == data["elig"][idx]).all(axis=(1, 2))
            & (data["cur_share"][idx] == data["share"][idx])
            & (data["cur_gpu"][idx] == data["gpu_y"][idx]).all(axis=1))
    return ~same


def split_indices(data: dict) -> dict:
    r = data["run"] % 10
    return {"train": np.flatnonzero(r < 8), "val": np.flatnonzero(r == 8),
            "test": np.flatnonzero(r == 9)}


def compute_norm(data: dict, idx: np.ndarray) -> dict:
    norm = {}
    for k in X_KEYS:
        x = data[k][idx].reshape(-1, data[k].shape[-1])
        norm[k] = (x.mean(0).astype(np.float32), np.maximum(x.std(0), 1e-3).astype(np.float32))
    return norm


def to_batch(data: dict, idx: np.ndarray, norm: dict, device="cpu") -> tuple[dict, dict]:
    x = {k: torch.from_numpy((data[k][idx] - norm[k][0]) / norm[k][1]).float().to(device)
         for k in X_KEYS}
    x["cur_elig"] = torch.from_numpy(data["cur_elig"][idx]).float().to(device)
    x["cur_share"] = torch.from_numpy(data["cur_share"][idx]).long().to(device)
    x["cur_gpu"] = torch.from_numpy(data["cur_gpu"][idx]).long().to(device)
    y = {"elig": torch.from_numpy(data["elig"][idx]).float().to(device),
         "share": torch.from_numpy(data["share"][idx]).long().to(device),
         "gpu": torch.from_numpy(data["gpu_y"][idx]).long().to(device),
         "change": torch.from_numpy(changed_mask(data, idx)).float().to(device)}
    return x, y


def normalise_one(x: dict, norm: dict, current_policy: dict) -> dict:
    """Live use: one encoded sample + the running policy -> batch-of-1 tensors."""
    out = {k: torch.from_numpy(((x[k] - norm[k][0]) / norm[k][1])[None]).float() for k in X_KEYS}
    cur = encode_target(current_policy)
    if cur is not None:                       # e.g. a hand-made 5 % policy has no combo index
        out["cur_elig"] = torch.from_numpy(cur["elig"][None]).float()
        out["cur_share"] = torch.tensor([int(cur["share"])])
        out["cur_gpu"] = torch.from_numpy(cur["gpu"][None]).long()
    return out
