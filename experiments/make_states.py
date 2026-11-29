"""Build the state bank (spec §6.5) and write its summary.

    scripts/gentle.sh states .venv/bin/python experiments/make_states.py

Resumable: each seed is one shard with a done marker under results/raw/states/shards; a stopped run skips the
finished shards. Output: results/raw/states/{states.parquet, branches.npz}, results/states/summary.md.
Options shrink the run for a smoke test (e.g. --normal 1100-1101 --degraded 3100-3101 --b 2 --out <dir>).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import s1  # noqa: E402,F401
from s1.states import BANK_DIR, BankConfig, load_states, make_bank, summary  # noqa: E402


def _range(s: str) -> range:
    if not s:
        return range(0)
    lo, _, hi = s.partition("-")
    return range(int(lo), int(hi or lo) + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal", default="1100-1139")
    ap.add_argument("--degraded", default="3100-3174")
    ap.add_argument("--b", type=int, default=BankConfig.b)
    ap.add_argument("--h", type=int, default=BankConfig.h)
    ap.add_argument("--normal-per-seed", type=int, default=BankConfig.normal_per_seed)
    ap.add_argument("--degraded-per-seed", type=int, default=BankConfig.degraded_per_seed)
    ap.add_argument("--pre-onset-only", action="store_true",
                    help="new degraded shards keep only states from the 20 windows before an incident onset")
    ap.add_argument("--out", default=str(BANK_DIR))
    ap.add_argument("--summary", default="results/states/summary.md")
    a = ap.parse_args()
    cfg = BankConfig(b=a.b, h=a.h, normal_per_seed=a.normal_per_seed, degraded_per_seed=a.degraded_per_seed,
                     pre_onset_only=a.pre_onset_only)
    t0 = time.time()
    make_bank(Path(a.out), _range(a.normal), _range(a.degraded), cfg, log=lambda m: print(m, flush=True))
    states = load_states(Path(a.out))
    text = summary(states) + f"\nGenerated in {time.time() - t0:.0f} s (this run; finished shards are skipped).\n"
    Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(a.summary).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
