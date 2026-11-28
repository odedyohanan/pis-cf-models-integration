"""A tiny disk cache for model calls: one JSON file per request.

Model calls take seconds; experiments are rerun often. The cache makes a rerun free and lets a stopped
night run continue where it stopped.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def request_key(model_id: str, revision: str, request: dict) -> str:
    """Stable key: the model, its exact weights revision, and the exact request (canonical JSON)."""
    blob = json.dumps({"model": model_id, "revision": revision, "request": request},
                      sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


class Cache:
    def __init__(self, path: Path):
        self.path = Path(path)

    def _file(self, key: str) -> Path:
        return self.path / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        f = self._file(key)
        if not f.is_file():
            return None
        return json.loads(f.read_text())

    def put(self, key: str, value: dict) -> None:
        f = self._file(key)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(value, ensure_ascii=False))
        tmp.replace(f)  # atomic: a killed run never leaves a half-written entry

    def drop(self, key: str) -> None:
        self._file(key).unlink(missing_ok=True)
