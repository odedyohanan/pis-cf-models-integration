# System One models in predictive infrastructure scheduling

A learning project. What can Cloudflare's "System One" models do inside a small simulated infrastructure
scheduler?

- **Clef** is a decision model: it answers questions with probabilities and never writes text.
- **Clairic** is an extraction model: it fills typed fields such as numbers, labels and estimates with
  ranges.

The models are compared with a reinforcement-learning scheduler (R6) and a learned GRU world model from an
earlier project of the author. Both run on the same simulator: 8 CPUs, 2 GPUs, three workloads, a new
policy every 0.5 s. Workload A is a latency-critical service with a 10 ms p99 SLO, B is GPU training, and C
is best-effort work.

Everything ran locally on an Apple M3 Pro laptop (36 GB), with the 4-bit MLX builds of both models. The
evaluation is learning-sized: development seeds and small samples, so the results are indicative and not
final.

## Start here

- [`explain/system-one.md`](explain/system-one.md): what "System One" means, compared with classical ML
  models and chat LLMs, and which parts are autoregressive and which are not.
- [`explain/clef.md`](explain/clef.md) and [`explain/clairic.md`](explain/clairic.md): each model in seven
  questions (problem, how it works, input, output, why, difference from the existing code, what we learned),
  with real inputs and outputs.
- [`explain/notes-runtime.md`](explain/notes-runtime.md): notes from reading the local runtime code.

## Results in one table

| experiment | question | short answer | report |
|---|---|---|---|
| E0 probe | Can the models read our telemetry? Where does the time go? | Reading: yes (Clef 81-100%, Clairic copies values 100%). Arithmetic: no. Time follows input length (about 3.6 ms per token); output is free or almost free. | [e0](results/e0/report.md) |
| E1 Clef as judge | Trouble now? Incident soon? Best next policy? | Trouble now: AUC 1.00. Incident soon: AUC 0.74, the same as "look at the newest p99". Choosing a policy: much better than random, not better than R6. | [e1](results/e1/report.md) |
| E2 Clairic as world model | Can it predict the next 10 s for a given policy? | Mostly "nothing changes". The GRU trained on the simulator is about 30% more accurate. The policy barely changes Clairic's forecast. | [e2](results/e2/report.md) |
| E3 scenario tree | Choose using Clairic's p10 / median / p90 as scenarios? | Ties with R6 (regret 0.83 against 0.93, CIs overlap); it mostly picks R6's choice. | [e3](results/e3/report.md) |
| E4 features | Do model answers help small classical models? | Not much: AUC 0.85 with them, 0.82 without, within noise. But they make readable trees. | [e4](results/e4/report.md) |
| E5 closed loop | Let the models run the scheduler every 2 s | Clef alone: worse (too careful). Clairic predicts + Clef judges: at or above R6 at the same rate on 3 easy seeds, but **16% below it on the hard seed**, where all model arms left CPUs idle. A decision takes about 1 min, against R6's 3 ms. | [e5](results/e5/report.md) |

The main lessons:

1. **They read the present very well, but they do not predict the future better than simple rules.**
2. **They are most useful when they are combined.** Clairic gives the "what if", Clef weighs it against the
   goal. Even combined, they did not beat R6, and under pressure they became too careful.
3. **Their speed and cost make them tools for slow decisions or for explaining decisions**, not for a 0.5 s
   control loop.

## How to run

Requirements: macOS on Apple Silicon (for MLX), Python 3.12, about 13 GB of free disk for the two models.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

The models are not downloaded by the code. Get the pinned revisions (see `REPOS` and `MODEL_REVISIONS` in
`s1/models.py`) from the Hugging Face repositories `mlx-community/clef-flash-4bit` and
`mlx-community/clairic-flash-4bit`, for example with `huggingface-cli download <repo> --revision <rev>`. Then:

```bash
.venv/bin/python -m s1.models --smoke
```

Experiments, in order (each script has `--help`; all model answers are cached under `results/raw/`, so a
rerun only calls the model for new requests):

```bash
scripts/gentle.sh states .venv/bin/python experiments/make_states.py
scripts/gentle.sh states2 .venv/bin/python experiments/make_states.py --degraded 3100-3399 --pre-onset-only
scripts/gentle.sh e0 .venv/bin/python experiments/e0_probe.py states
scripts/gentle.sh e1 .venv/bin/python experiments/e1_clef.py offline
.venv/bin/python experiments/e1_clef.py analyze && .venv/bin/python experiments/e1_clef.py summary
scripts/gentle.sh e2 .venv/bin/python experiments/e2_world_model.py offline
.venv/bin/python experiments/e2_world_model.py analyze && .venv/bin/python experiments/e2_world_model.py summary
.venv/bin/python experiments/e3_tree.py
scripts/gentle.sh e4 .venv/bin/python experiments/e4_features.py offline
.venv/bin/python experiments/e4_features.py analyze
.venv/bin/python -m s1.closed_loop
scripts/gentle.sh e5 .venv/bin/python experiments/e5_pipeline.py --arm clairic_clef
.venv/bin/python experiments/e5_pipeline.py --summary
```

Run with `S1_MEMORY_GB=16` for the `clairic_clef` arm, because it loads both models in one process.

### Laptop safety

Running a 9B model for hours makes a laptop hot. The code protects it (`s1/gpu_guard.py`):

- After every model call, the GPU rests as long as the call took (a 50% duty cycle, `S1_PAUSE_RATIO`).
- MLX memory is capped (`S1_MEMORY_GB`, default 10; `S1_CACHE_GB`, default 1).
- Every 10 calls, macOS's thermal state is checked. When the system reports a heat limit, work pauses
  (`S1_COOLDOWN_S`).
- Run one model job at a time. `scripts/gentle.sh` runs a job in the background with low CPU priority, and
  `scripts/stop.sh` stops it.

Note that `taskpolicy -b` (inside `gentle.sh`) slows the CPU work, but **not** the GPU. The rest between
calls is what keeps the GPU cool.

## Layout

```
s1/            the new code: model wrappers + cache, renderers (telemetry -> text), state bank, metrics,
               Clef/Clairic task builders, scenario tree, pipeline controller, GPU guard
experiments/   one script per experiment (E0-E5) and the state-bank builder
foundation/    simulator, R6, GRU world model and Step A, copied from earlier projects (see its README)
checkpoints/   R6 and GRU weights
results/       one report per experiment (raw outputs and the model cache in results/raw/ are not committed)
explain/       explainers in simple English
tests/         unit tests (no model needed; model calls are faked)
```

## Licenses

The code is MIT (see `LICENSE`). Clef-Flash and Clairic-Flash are Apache-2.0 and are not included in this
repository.
