# E2: Clairic as a world model

Date: 2026-11-28. Model: Clairic-Flash, 4-bit MLX build, run locally on an Apple M3 Pro (36 GB).
Script: `experiments/e2_world_model.py` (parts `offline`, `analyze`, `summary`). Numbers: `results/raw/e2/summary.json`
(not committed; rebuild with `python experiments/e2_world_model.py summary`).

## Question

A world model answers: "if I apply this policy now, what happens next?" The project already has one: the
GRU, trained on our simulator. Clairic was never trained on our system. Can it read 4 s of telemetry plus a
candidate policy and predict the next 10 s?

- **Accuracy**: is it closer to the truth than the GRU and than "nothing changes" (persistence)?
- **Uncertainty**: do its p10-p90 ranges contain the truth about 80% of the time?
- **Action sensitivity**: does the forecast change with the policy, in the right direction?

## Setup

- **100 states**: 60 normal and 40 degraded, half of them "hot" (in trouble now, or an incident within
  10 s). This gives 500 (state, candidate) pairs. There are also 100 "blind" calls, which see the same state
  but no policy.
- **One request per (state, candidate)**: 16 `estimate` fields, for 4 metrics × 4 horizons (0.5 s, 1.5 s, 5 s
  and 10 s ahead). The metrics are:
  - A's p99 latency;
  - A's queue length;
  - B's training rate;
  - C's work per window.

  Ruling R4: 16 estimates instead of 4 `forecast` fields. A forecast is expanded into one field per step
  anyway, and the steps we skip would cost tokens.
- **Truth**: the mean of 8 simulator futures for that candidate.
- **Baselines**:
  - the GRU (normal states only; it was trained on normal traffic);
  - persistence (the newest value stays);
  - Clairic blind (no policy).
- **Errors**: for p99 and queue, in log10 units (0.3 means "off by a factor of 2"); for B and C, in their own
  units.

## A real example (state n1111-82, normal traffic, R6's pick = "no change")

End of the input (the 8 windows are the same text as in E1, then one policy line):

> At t=41.5 s: A gets 2650 requests/s, p99 latency 7.11 ms, 4 requests waiting (0 overdue), 3 late, [...]
> Next policy, applied now and kept for the next 10 s: no change: the current policy stays.

One of the 16 fields: `{"type": "estimate", "min": 0.5, "max": 2000, "scale": "log", "unit": "ms",
"instructions": "Predict workload A's p99 latency in the window 1.5 s after the newest window, if the next
policy below is applied and kept."}`

Clairic's answers for A's p99. All 16 values came from **one pass** over 3,093 input tokens (1,136 state +
1,957 schema), took 11.9 s and produced 0 output tokens:

| ahead | Clairic median [p10, p90] | GRU | persistence | truth (mean of 8 futures) |
|---|---|---|---|---|
| 0.5 s | 7.0 [6.0, 8.0] | 6.9 | 7.1 | 11.1 |
| 1.5 s | 6.9 [5.3, 8.3] | 7.1 | 7.1 | **131** |
| 5 s | 6.7 [5.1, 8.8] | 7.0 | 7.1 | **626** |
| 10 s | 6.6 [4.3, 9.4] | 7.0 | 7.1 | **1,180** |

An incident was about to start, and **all three predictors missed it completely**. Clairic's *mean* (9.6 ms
at 10 s, against a median of 6.6) shows a small fat tail to the right, but the p90 is still 9.4 ms. For one
of the other candidates, the truth goes to 3,900 ms, above the field's 2,000 ms max, so Clairic could not
have said it even if it knew.

## Results

### Accuracy (all 500 pairs; for normal states, the GRU too). Mean absolute error, 95% CI in brackets.

A's p99 (log10 units; lower is better):

| ahead | Clairic | Clairic blind | persistence | GRU (normal only) | Clairic on normal |
|---|---|---|---|---|---|
| 0.5 s | 0.12 [0.10, 0.14] | 0.12 | 0.13 | **0.07** | 0.12 |
| 1.5 s | 0.21 [0.18, 0.24] | 0.20 | 0.22 | **0.18** | 0.22 |
| 5 s | 0.49 [0.44, 0.55] | 0.50 | 0.51 | **0.35** | 0.45 |
| 10 s | 0.66 [0.59, 0.73] | 0.68 | 0.71 | **0.49** | 0.57 |

Other metrics at 1.5 s:

| metric | Clairic | blind | persistence | GRU (normal) |
|---|---|---|---|---|
| A queue (log10) | 0.60 | 0.59 | **0.57** | 0.45 (normal) |
| B rate (batches/s) | 165 | 129 | **115** | 56 (normal) |
| C work (core-ms) | 451 | 472 | **427** | 146 (normal) |

### Uncertainty: share of true futures inside Clairic's p10-p90 (target 0.80)

| metric | 0.5 s | 1.5 s | 5 s | 10 s |
|---|---|---|---|---|
| A p99 | 0.84 | 0.89 | 0.78 | 0.75 |
| A queue | 0.53 | 0.47 | 0.42 | 0.31 |
| B rate | 0.67 | 0.66 | 0.64 | 0.67 |
| C work | 0.81 | 0.81 | 0.78 | 0.77 |

### Action sensitivity at 1.5 s (per state, across its 5 candidates)

| metric | rank correlation with the truth (1 = perfect order) | spread of Clairic's forecasts vs. the true spread |
|---|---|---|
| A p99 | 0.31 | 0.09 vs 0.27 (log10): about 1/3 |
| A queue | 0.38 | 0.23 vs 0.45: about 1/2 |
| B rate | 0.36 | 230 vs 252 |
| C work | 0.39 | 590 vs 1,086: about 1/2 |

### Time and cost

- Each call reads about 3,190 input tokens (about 1,140 of them are the state; the rest is the 16-field
  schema) in **one pass**. Time per call: p50 12.1 s, p95 12.5 s.
- All 600 calls took 3.5 h on this laptop, half of it rest.
- On Workers AI, the 500 calls would cost about $0.16 at the promo price ($0.38 at list price). That is
  about $0.0008 per (state, candidate) at list price.

## What we learned

1. **Clairic is a persistence model with a small twist.** For A's p99, it is a little better than
   "nothing changes", but the CIs overlap. For the queue, B and C, it is *worse* than persistence. Never
   trained on our system, it mostly copies the newest value.
2. **The GRU, trained on this simulator, wins clearly** wherever it applies (normal states): about 30% lower
   p99 error at 5-10 s, and 2-3× lower error on B and C. A small model trained for one system beats a
   general 9B model that reads text.
3. **The policy barely moves the forecast.** With and without the policy line, the errors are almost equal.
   Across candidates, Clairic's p99 forecasts spread about one third as much as the truth does. The order of
   the candidates is only weakly right (rank correlation 0.3-0.4). For B's rate, adding the policy made the
   forecast *worse* (165 against 129 blind): Clairic reacts to "B GPUs 0,1 -> 1" with drops that the
   simulator does not show that fast.
4. **The uncertainty is honest for latency, but not for the queue.** For p99 and C, about 80% of the truth
   lies in p10-p90, as it should. For the queue, the ranges are much too narrow (31-53%).
5. **Incidents are not predicted.** The example above is typical: an incident from a calm-looking state is
   invisible to all three predictors. The trouble shows only in the next windows, which the input does not
   contain.
6. **What is non-autoregressive here:**
   - All 16 estimates came from one shared pass (passes = 1 in every call), with zero output tokens.
   - The cost is the input, and more than half of it was the schema (field instructions). A shorter schema,
     or a reused cached prefix of the state (the prefix-caching side quest), would cut the time by about
     2×.

## What went wrong / limits

- The 2,000 ms max on the p99 field clips the worst futures (one true value was 3,900 ms). Errors at 10 s are
  partly a range problem.
- "Truth" is the mean of 8 futures. For a fat-tailed metric like p99, the mean is pulled up by one bad
  future, and Clairic is compared with its *median*. For the GRU and persistence we compare single values
  with the same mean, so the comparison is fair between predictors but harsh for all of them.
- Learning-sized: 100 states, development seeds. The GRU is compared on normal states only (§9a of the
  spec).
