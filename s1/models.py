"""Thin wrappers around Clef and Clairic, run locally with MLX.

Both models are the community MLX 4-bit conversions of Cloudflare's open models. They include the trained
output heads and Cloudflare's request format ("System One" requests), so the request and response bodies are
the same as on Workers AI.

- Clef reads `state` + `questions` and returns a probability for every option (no generated text).
- Clairic reads `state` + `fields` and returns typed values, estimates and forecasts.

Every call goes through a disk cache and records its wall time, so experiments can be stopped and rerun.
A failed call is recorded as an error (not raised), so a long run never stops on one bad answer.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

from s1.cache import Cache, request_key

REPOS = {
    "clef-flash-4bit": "mlx-community/clef-flash-4bit",
    "clairic-flash-4bit": "mlx-community/clairic-flash-4bit",
}
MODEL_REVISIONS = {
    "clef-flash-4bit": "b5adbe2c3a95200d4bf04a0727c8ec457157d5e1",
    "clairic-flash-4bit": "ae97c5d2864c8982cf79eaf7cf2c2d27e46885f4",
}
PUBLIC_NAMES = {"clef-flash-4bit": "clef-flash", "clairic-flash-4bit": "clairic-flash"}
CACHE_ROOT = Path("results/raw/cache")

Backend = Callable[[dict], dict]


def model_dir(variant: str) -> Path:
    """Local folder of the pinned model revision (downloaded beforehand; never downloads here)."""
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(REPOS[variant], revision=MODEL_REVISIONS[variant], local_files_only=True))


def local_backend(variant: str) -> Backend:
    """Load the model once and return a function `request -> response`.

    Memory is capped first (see `s1.gpu_guard`); load one model per process when possible.
    """
    from s1.gpu_guard import MEMORY_GB, apply_memory_limits
    apply_memory_limits()
    path = model_dir(variant)
    sys.path.insert(0, str(path))
    if variant.startswith("clef"):
        import clef_mlx
        model = clef_mlx.load(path, backend="lm")  # text only; we never send images
        return model.systemone
    import clairic_mlx
    model = clairic_mlx.load(path, memory_limit_gb=MEMORY_GB)
    return lambda request: clairic_mlx.systemone(model, request)


def peak_memory_gb() -> float:
    import mlx.core as mx
    return mx.get_peak_memory() / 1e9


class _Model:
    variant: str

    def __init__(self, variant: str, cache: Cache | None = None, backend: Backend | None = None,
                 throttle=None):
        self.variant = variant
        self.revision = MODEL_REVISIONS.get(variant, "test")
        self.cache = cache if cache is not None else Cache(CACHE_ROOT / variant)
        self._backend = backend
        if throttle is None:  # always throttled unless a caller passes its own (tests pass a no-op)
            from s1.gpu_guard import Throttle
            throttle = Throttle()
        self.throttle = throttle

    def cached(self, request: dict) -> dict | None:
        """The cached response for a request, or None; never calls the model."""
        return self.cache.get(request_key(self.variant, self.revision, request))

    @property
    def backend(self) -> Backend:
        if self._backend is None:
            self._backend = local_backend(self.variant)
        return self._backend

    def _call(self, request: dict) -> dict:
        key = request_key(self.variant, self.revision, request)
        hit = self.cache.get(key)
        if hit is not None:
            hit["_meta"]["cached"] = True
            return hit
        t0 = time.perf_counter()
        error = None
        try:
            response = self.backend(request)
        except Exception as e:  # recorded, not raised: one bad answer must not stop a night run
            response, error = {"answers": {}}, f"{type(e).__name__}: {e}"
        response = dict(response)
        response["_meta"] = {"wall_s": time.perf_counter() - t0, "cached": False, "error": error,
                             "usage": response.get("usage", {}), "key": key}
        self.cache.put(key, response)
        if self.throttle is not None:
            self.throttle.after_call(response["_meta"]["wall_s"])
        return response

    def forget_errors(self, request: dict) -> None:
        """Drop a cached error so the next call retries it."""
        key = request_key(self.variant, self.revision, request)
        hit = self.cache.get(key)
        if hit is not None and hit["_meta"]["error"]:
            self.cache.drop(key)


class Clef(_Model):
    def __init__(self, variant: str = "clef-flash-4bit", cache: Cache | None = None, backend: Backend | None = None,
                 throttle=None):
        super().__init__(variant, cache, backend, throttle)

    def request(self, state: str, questions: dict) -> dict:
        return {"model": PUBLIC_NAMES.get(self.variant, self.variant), "state": state, "questions": questions}

    def ask(self, state: str, questions: dict) -> dict:
        return self._call(self.request(state, questions))


class Clairic(_Model):
    def __init__(self, variant: str = "clairic-flash-4bit", cache: Cache | None = None,
                 backend: Backend | None = None, throttle=None):
        super().__init__(variant, cache, backend, throttle)

    def request(self, state: str, fields: dict, options: dict | None = None) -> dict:
        req: dict[str, Any] = {"state": state, "fields": fields}
        if options:
            req["options"] = options
        return req

    def extract(self, state: str, fields: dict, options: dict | None = None) -> dict:
        return self._call(self.request(state, fields, options))


def _smoke() -> None:
    state = json.dumps({"A": {"p99_ms": 14.2, "slo_p99_ms": 10, "queue_len": 340}, "B": {"rate": 820}})
    clef = Clef(cache=Cache(CACHE_ROOT / "smoke"))
    r = clef.ask(state, {"slo_violated": {"type": "noul", "instructions": "Is A's p99 latency above its SLO?"}})
    print("clef", json.dumps(r["answers"]), round(r["_meta"]["wall_s"], 2), "s")
    clairic = Clairic(cache=Cache(CACHE_ROOT / "smoke"))
    r = clairic.extract(state, {"a_queue": {"type": "number"}})
    print("clairic", json.dumps(r["answers"]["a_queue"].get("value")), round(r["_meta"]["wall_s"], 2), "s")
    print("peak memory", round(peak_memory_gb(), 2), "GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    if ap.parse_args().smoke:
        _smoke()
