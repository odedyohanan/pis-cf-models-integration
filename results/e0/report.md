# E0: can the models read our telemetry, and how does their inference behave?

Date: 2026-11-28. Models: Clef-Flash and Clairic-Flash, 4-bit MLX builds, run locally on an Apple M3 Pro
laptop (36 GB). Script: `experiments/e0_probe.py`. Raw outputs: `results/raw/e0/` (not committed).

## Question

Before using the models for decisions or predictions, check three simple things:

1. Can they **read** our data? We ask questions whose answers are written in the input.
2. How do they **spend time**? Which part of the work grows with what?
3. Which **text format** of the telemetry works better: compact JSON or plain English sentences?

If a model cannot read the state, later experiments with it would not mean anything.

## Setup

- **77 real states.** R6 (the RL scheduler) runs the simulator. 50 states from normal 60 s scenarios
  (development seeds 1100-1104, every 12th window) and 27 from degraded 300 s scenarios (seeds 3400-3409,
  picked where A's latency SLO is broken, plus one random window each). Each state = the last 8 windows of
  telemetry (8 x 0.5 s = 4 s of history).
- **Two renderers** (`s1/render.py`): `json` (about 3,000 characters) and `words` (plain sentences, about
  2,700 characters).
- **Clef** gets 4 questions with known answers. **Clairic** gets 6 fields with known answers: 4 values to
  copy, 2 small calculations.
- The truth is computed from the same rounded numbers the model sees.
- Each model ran in its own process. The GPU rested after each call as long as the call took (see "What went
  wrong").

## A real example

A degraded state where A's latency is breaking the SLO (plain-words renderer, start of the input):

> A machine with 8 CPUs and 2 GPUs runs three workloads. A is a latency-critical service (SLO: p99 latency
> at most 10 ms). [...] A p99 latency rose from 6.17 ms to 41 ms in the last 8 windows. A queue rose from 1
> requests to 6 requests in the last 8 windows. B training rate fell from 1000 batches/s to 0 batches/s [...]
> At t=206 s: A gets 1620 requests/s, p99 latency 6.17 ms, 1 requests waiting (0 overdue), 0 late, using
> 2.1 CPU cores; [...]

**Clef** (questions in, probabilities out; no text is generated):

| question | type | Clef's answer | truth |
|---|---|---|---|
| Is A's p99 in the newest window above its 10 ms SLO? | noul (yes/no) | yes, p = 0.88 | yes |
| Is A's queue longer than in the oldest window? | noul | yes, p = 0.74 | yes |
| Which workload uses the most CPU cores? | choice A/B/C | A 0.56, C 0.38, B 0.06 | A |
| How high is A's p99? | score, 4 levels | "more than 20 ms" 0.96, expected level 2.93 | level 3 |

**Clairic** (fields in, typed values out):

| field | type | Clairic's answer | confidence | truth |
|---|---|---|---|---|
| A's p99 latency | number | 41.0 (3 tokens written) | 0.99 | 41 |
| A's queue length | number | 6 (2 tokens) | 0.99 | 6 |
| B's training rate | number | 0.0 (2 tokens) | 1.00 | 0 |
| GPU 0 temperature | number | 77.5 (5 tokens) | 0.81 | 79.3 (wrong) |
| sum of CPU cores of A, B, C | compute | 5.45 | 0.16 | 5.41 (within 1 %) |
| p99 change, newest minus oldest | compute | 34.8 | 0.53 | 34.83 |

Usage of this one Clairic request: 1,153 state tokens, 6,631 input tokens in total over 5 passes, 12
output tokens.

## Results: reading

Share of correct answers over 77 states. "Majority" = always giving the most common answer.

| Clef question | JSON | words | majority |
|---|---|---|---|
| p99 above the SLO? | 69/77 (90 %) | **77/77 (100 %)** | 73 % |
| p99 level (4 levels) | 64/77 (83 %) | **75/77 (97 %)** | 55 % |
| queue growing? | 58/77 (75 %) | **62/77 (81 %)** | 55 % |
| which workload uses most cores? | **66/77 (86 %)** | 57/77 (74 %) | 56 % |

| Clairic field | JSON | words |
|---|---|---|
| copy A's p99 | 77/77 | 77/77 |
| copy A's queue length | 77/77 | 77/77 |
| copy B's rate | 77/77 | 77/77 |
| copy GPU 0 temperature | 76/77 | 61/77 (renderer bug, see below) |
| add 3 numbers (total cores, within 1 %) | 36/77 (47 %) | 26/77 (34 %) |
| subtract 2 numbers (p99 change) | 51/77 (66 %) | 60/77 (78 %) |

Is Clairic's `confidence` a useful warning sign? We measured how well it separates right from wrong
answers. 1.0 means perfectly, 0.5 means no better than a coin. The number is called AUC.

- GPU temperature: 0.76. Median confidence is 0.98 when right, 0.85 when wrong.
- p99 change: 0.79. Median confidence is 0.51 when right, 0.21 when wrong.
- Total cores: 0.48. Confidence is about 0.17 whether the answer is right or wrong, so it tells us nothing.

The wrong sums are off by 0.1 to 1 core (for example 7.08 instead of 8.0). Many wrong differences have the
wrong sign when the change is tiny (-0.2 instead of +0.02).

## Results: where the time goes

Measured with one state (JSON renderer, 8 windows), median of 3 uncached calls. These are model times;
the rest time is not counted.

**Clef**

| what changed | input tokens | time |
|---|---|---|
| 1 window of history, 1 yes/no question | 456 | 1.8 s |
| 4 windows | 929 | 3.4 s |
| 8 windows | 1,564 | 5.6 s |
| 1 choice with 2 options | 1,551 | 5.6 s |
| 1 choice with 20 options | 1,942 | 7.0 s |
| 8 yes/no questions | 2,181 | 7.8 s |
| 32 yes/no questions | 4,338 | 15.6 s |

Output tokens: always 0.

**Clairic**

| what was asked | input tokens | output tokens | passes | time |
|---|---|---|---|---|
| 1 number, 1 window | 421 | 2 | 2 | 1.8 s |
| 1 number, 8 windows | 1,529 | 2 | 2 | 5.7 s |
| 5 numbers | 7,670 | 10 | 2 | 28.8 s |
| 1 short text | 1,533 | 4 | 4 | 6.0 s |
| 1 estimate (a distribution) | 1,629 | 0 | 1 | 6.0 s |
| 5 estimates | 1,887 | 0 | 1 | 6.9 s |
| 1 forecast, 20 steps | 3,209 | 0 | 1 | 11.8 s |

What the timing shows:

- **Time follows input tokens, almost exactly:** about 3.6 ms per input token on this laptop for both models.
  Reading the input (the "prefill") is nearly all the work. Writing output is almost free, because the
  outputs are a few tokens or none.
- **Clef:** more options or more questions cost only the tokens of their own text. 20 options instead of 2
  added 1.4 s, not 10x. All options are scored at the same time by the head after one reading pass.
- **Clairic, numbers:** 5 numbers cost 5x one number (28.8 s against 5.7 s), because every generated field
  re-reads the whole state.
- **Clairic, estimates:** 5 estimates cost almost the same as one (6.9 s against 6.0 s). They share one
  reading pass and come out of a typed head with 0 output tokens.
- **Clairic, forecasts:** a 20-step forecast is internally 20 estimates. It costs one pass plus the extra
  schema text (11.8 s).

This matches the code we read (`explain/notes-runtime.md`). Clef is non-autoregressive. Clairic is
non-autoregressive for estimates and forecasts. For number and text fields it is autoregressive: it writes
a few tokens per field, in parallel, but every field re-reads the input.

## Cost and resources

| | Clef | Clairic |
|---|---|---|
| model time per state, words / JSON (median) | 6.0 / 7.2 s | 25.3 / 31.9 s |
| peak memory (one model per process) | 6.2 GB | 8.0 GB |
| whole accuracy run, both renderers (wall time incl. rest) | 20 min | 88 min |
| input tokens, both renderers | 274 k | 1.14 M |
| would-be Workers AI cost at $0.24 per M input tokens | $0.07 | $0.27 |

## Decision for later experiments

**Plain words** (`results/e0/choice.json`): shorter (about 20 % fewer tokens, so faster), and better on
most Clef questions, including the ones that matter most later ("is the SLO broken?": 100 %). JSON was
better for comparing three numbers (most cores). Both renderers were fixed after this run (see below), so
words should do at least as well as measured here.

Go / no-go: **go for both models.** Clef reads states well enough to be tested as a judge. Clairic copies
values perfectly. Its arithmetic is weak, so later experiments should not ask Clairic to calculate. Ask for
estimates and forecasts (its typed heads) instead, or give it the numbers already computed.

## What went wrong

- **The laptop got hot and memory filled up during the first attempt.** `scripts/gentle.sh` keeps CPU work
  on the efficiency cores, but it does **not** limit the GPU, where MLX runs. The GPU stayed at about 98 %
  for over 10 minutes. Both models were loaded in one process (13 GB), MLX was allowed to keep up to 75 %
  of RAM as cache, and another job ran in parallel. The run was stopped. Fixes (`s1/gpu_guard.py`):
  - the GPU now rests after every call for as long as the call took (measured: about 4 s near 100 %, then
    about 4 s near 7 %);
  - MLX memory is capped at 10 GB with 1 GB of cache, and each run loads one model;
  - every 10 calls the code reads macOS's thermal state and pauses when it reports any warning.
  
  In the repeated runs the heat guard never had to act.
- **Two renderer bugs, found by reading the model's inputs and mistakes:**
  - the words renderer listed GPU temperatures without saying which GPU is which. Clairic often took the
    wrong one: 61/77 against 76/77 with JSON;
  - window times were rounded to 3 digits, so 206.0 s and 206.5 s both appeared as "206 s".
  
  - found later (before E1): policies were described wrongly. An empty CPU list means "any CPU" but was
    shown as "CPUs none". No E0 question was about policies, so these results are not affected.

  All three are fixed (with tests). These E0 numbers are from the old renderers.
- **Clairic's arithmetic** is weak, as Cloudflare itself says. Adding three numbers was right only 34-47 %
  of the time, and confidence did not warn about it.

## What we learned

- These models are **readers**. Nearly all of their cost is reading the input once. That is the practical
  meaning of "System One" here: one fast reading pass and an answer, with no step-by-step reasoning in
  text.
- **Clef** gives a probability for every option. The probabilities are informative: the true answer got a
  mean probability of 0.90 to 0.97 on the SLO and level questions in the words format.
- **Clairic** is excellent at copying values and gives typed distributions (estimates) almost for free.
  It is unreliable at even small arithmetic.
- How we write the state matters as much as the model. Two small formatting bugs cost up to 20 points of
  accuracy on one field.
