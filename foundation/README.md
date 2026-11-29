# Foundation (copied code)

This folder is a copy of the code this project builds on. It comes from earlier projects of the author:

- `sim/` — the cluster simulator (8 CPUs, 2 GPUs, three workloads A/B/C, a new policy every 500 ms);
- `sched/` — the reinforcement-learning scheduler R6 (an "RL student"), controllers and the CP-SAT MPC teacher;
- `worldmodel/` — the GRU world model that predicts the next window of telemetry;
- `pis/` — the glue from the predictive-scheduler project: adapters, candidate policies, the Step A evaluator
  and decision loop, a numba port of the simulator (`fastsim.py`), statistics, degraded scenarios and the
  incident rule (`phase_b/`).
- `configs/` — Step A's chosen parameters and the frozen incident rule.

Checkpoints (R6, the GRU and four more GRU ensemble members) are in `../checkpoints/`.

Copied on 2026-11-28, MIT license (same author). Only what this project imports was copied.

## What was changed

- Imports and path resolution (`pis/config.py`, a few lines in `pis/adapters.py` and `pis/forecaster.py`), so
  everything resolves inside this repository.
- The fast numba simulator is the default here (`S1_PYTHON_SIM=1` selects the Python one). It produces
  bit-identical telemetry.
- `sim/simulator.py`: three uses of Python's built-in `sum()` replaced by `_lsum()`, plain left-to-right
  addition. Python 3.12 (needed by the model runtimes) made `sum()` of Python floats more exact, which changed
  the last digit of some results compared with Python 3.11, where the simulator was verified. With `_lsum()`
  the telemetry of full R6 episodes is byte-identical to the original under Python 3.11.

Everything else is byte-identical to the originals.
