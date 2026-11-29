"""Keep local model runs cool and inside memory.

`scripts/gentle.sh` slows down CPU work only; it does not limit the GPU, where MLX runs the models. Measured:
a run under gentle.sh kept the GPU at about 98 % and filled memory and swap. This module adds three limits:

1. Duty cycle: after every real model call, rest for `pause_ratio` x the call's time (1.0 = the GPU works
   at most about half of the time).
2. Memory caps: MLX may use at most `memory_gb` and keeps at most `cache_gb` of freed buffers for reuse.
3. Heat guard: every `check_every` calls, read macOS's thermal state (`pmset -g therm`, no admin needed);
   if the system reports any thermal or performance warning or a CPU speed limit below 100 %, rest for
   `cooldown_s` and check again.

Settings come from environment variables so a night run can be tuned without code changes:
S1_PAUSE_RATIO (default 1.0), S1_MEMORY_GB (10), S1_CACHE_GB (1), S1_COOLDOWN_S (120).
"""
from __future__ import annotations

import os
import re
import subprocess
import time

PAUSE_RATIO = float(os.environ.get("S1_PAUSE_RATIO", "1.0"))
MEMORY_GB = float(os.environ.get("S1_MEMORY_GB", "10"))
CACHE_GB = float(os.environ.get("S1_CACHE_GB", "1"))
COOLDOWN_S = float(os.environ.get("S1_COOLDOWN_S", "120"))
CHECK_EVERY = 10


def apply_memory_limits(memory_gb: float = MEMORY_GB, cache_gb: float = CACHE_GB) -> None:
    import mlx.core as mx
    mx.set_memory_limit(int(memory_gb * 1e9))
    mx.set_cache_limit(int(cache_gb * 1e9))


def thermal_status(text: str | None = None) -> dict:
    """Parse `pmset -g therm`. `hot` is True when macOS reports any warning or a speed limit below 100."""
    if text is None:
        try:
            text = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=10).stdout
        except Exception:
            return {"hot": False, "raw": "unavailable"}
    limits = [int(x) for x in re.findall(r"Speed_Limit\s*=\s*(\d+)", text)]
    warning = re.search(r"(thermal|performance) warning level (?!has been recorded)", text, re.I) is not None
    no_record = text.count("No ") >= 2 and not limits
    hot = (bool(limits) and min(limits) < 100) or (warning and not no_record)
    return {"hot": hot, "speed_limits": limits, "raw": " | ".join(text.split("\n")[:4]).strip()}


def gpu_utilization() -> int | None:
    """GPU 'Device Utilization %' from ioreg (no admin needed); None if unavailable."""
    try:
        out = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return None
    m = re.search(r'"Device Utilization %"=(\d+)', out)
    return int(m.group(1)) if m else None


class Throttle:
    def __init__(self, pause_ratio: float = PAUSE_RATIO, cooldown_s: float = COOLDOWN_S,
                 check_every: int = CHECK_EVERY, sleep=time.sleep, status=thermal_status, log=print):
        self.pause_ratio, self.cooldown_s, self.check_every = pause_ratio, cooldown_s, check_every
        self.sleep, self.status, self.log = sleep, status, log
        self.calls = 0
        self.rested_s = 0.0
        self.cooldowns = 0

    def after_call(self, wall_s: float) -> None:
        self.calls += 1
        pause = self.pause_ratio * wall_s
        if pause > 0:
            self.sleep(pause)
            self.rested_s += pause
        if self.calls % self.check_every == 0:
            st = self.status()
            while st["hot"]:
                self.cooldowns += 1
                self.log(f"heat guard: {st['raw']} -> resting {self.cooldown_s:.0f} s")
                self.sleep(self.cooldown_s)
                self.rested_s += self.cooldown_s
                st = self.status()
