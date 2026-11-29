# E4: Clairic and Clef as feature extractors for small classical models

Date: 2026-11-29. Model: Clairic-Flash (4-bit MLX, local M3 Pro). The Clef features are reused from E1.
Script: `experiments/e4_features.py` (parts `offline`, `analyze`). Numbers and trees:
`results/raw/e4/results.json` (not committed).

## Question

Instead of letting the big model decide, use it as a **feature extractor**:

1. ask it a few questions per state;
2. turn the answers into numbers;
3. give those numbers to a small, fast, explainable model (a depth-3 tree, logistic regression, or gradient
   boosting).

Do these features help, compared with features computed straight from the telemetry?

## Setup

- **394 states** of the state bank. Every state got one Clairic call; no call failed.
- **Three feature sets**:
  - `raw` (13 numbers, plain code, no model): the newest window (p99, queue, overdue, late, A's rate and
    cores, B's rate, C's work, hottest GPU) and the change over the last 4 windows of p99, queue, A's rate
    and B's rate.
  - `model` (9 numbers):
    - from Clairic: A's p99 in 10 s, A's queue in 10 s, risk of an incident (3 `estimate` fields), and the
      trend (an `enum`: rising / flat / falling);
    - from Clef (E1's answers): p(trouble now), p(incident soon), expected severity, p(trouble in 1.5 s).
  - `both`: the two sets together.
- **Targets**:
  - `incident_soon`: an SLO incident starts within 10 s on the real R6 run. All 394 states, 97 positives.
  - `r6_is_best`: R6's own pick is one of the best candidates. 160 normal states, 96 positives. This is ruling
    R7: "when can we trust R6?"
- **Evaluation**: 5-fold cross-validation grouped by scenario seed, so states of one scenario are never in
  both train and test. Scores: AUC and recall at 10% false alarms.

## A real example

The four Clairic fields (all from one request, about 2,940 input tokens, 11.5 s):

```json
{"p99_10s":   {"type": "estimate", "min": 0.5, "max": 2000, "scale": "log", "unit": "ms",
               "instructions": "Predict workload A's p99 latency 10 s after the newest window if nothing changes."},
 "queue_10s": {"type": "estimate", "min": 1, "max": 20000, "scale": "log", "unit": "requests", "instructions": "..."},
 "risk":      {"type": "estimate", "min": 0, "max": 1,
               "instructions": "Probability that workload A breaks its 10 ms p99 SLO in most windows of the next 10 s if nothing changes."},
 "trend":     {"type": "enum", "enum": ["rising", "flat", "falling"],
               "instructions": "Direction of workload A's latency and queue over the shown windows."}}
```

The three estimates come from the one shared pass with no tokens written. The `enum` label is **written**
(autoregressive). That is why these calls used 4-5 passes, while E2's 16 estimates always used exactly 1.
The extra passes are short decode steps on top of the input that was already read, so the time per call
(11.5 s) stayed in line with the input length.

## Results (cross-validated; higher is better)

`incident_soon`, 394 states, 97 positives:

| features | depth-3 tree AUC / recall@10%FA | logistic | boosting |
|---|---|---|---|
| raw | 0.76 / 0.47 | 0.81 / 0.53 | 0.82 / **0.59** |
| model | 0.77 / 0.32 | 0.73 / 0.47 | 0.83 / 0.39 |
| both | 0.75 / 0.32 | 0.78 / 0.51 | **0.85** / 0.57 |

`r6_is_best`, 160 normal states, 96 positives:

| features | depth-3 tree | logistic | boosting |
|---|---|---|---|
| raw | 0.59 / 0.12 | 0.59 / 0.07 | 0.64 / 0.17 |
| model | 0.51 / 0.00 | 0.61 / 0.08 | 0.58 / 0.24 |
| both | 0.61 / 0.09 | 0.59 / 0.10 | **0.69** / 0.28 |

There are no confidence intervals here. With samples this size, E1 had CIs of about ±0.07 on AUC, so
differences smaller than about 0.05 are noise.

### What the depth-3 tree learned (`incident_soon`, both feature sets, trained on all states)

```
p99 now <= 6.85 ms
├── Clairic's queue in 10 s <= 3.65 ──► incident only if A uses > 4 cores
└── Clairic's queue in 10 s >  3.65 ──► incident if the queue did NOT grow in the last 2 s
p99 now >  6.85 ms
├── Clef p(trouble in 1.5 s) <= 0.08 ──► incident if B trains < 771 batches/s
└── Clef p(trouble in 1.5 s) >  0.08 ──► incident unless Clef's severity > 3.54 (already badly broken)
```

The tree is readable. It mixes a raw number (p99 now) with model answers. The last split is a good sign of
what the target means: when the SLO is *already* badly broken, no *new* incident can start.

## What we learned

1. **The model features did not add much.** For incident prediction, raw telemetry alone with boosting gives
   AUC 0.82. Adding Clairic and Clef gives 0.85: maybe a small gain, but inside the noise. Model features
   alone reach the same level (0.83), so they carry the same information, not new information.
2. **That matches E1 and E2.** Clairic's "p99 in 10 s" is mostly today's p99 (E2), and Clef's
   "incident soon" ties with the newest p99 (E1). Their answers are a smooth summary of the present, not a
   look into the future.
3. **"When to trust R6" is hard for everyone.** The best AUC is 0.69, with all features and boosting; the
   others are 0.51-0.64. With 160 states and a weak signal, this is close to guessing. A small hint: with
   both feature sets the boosting model is best, so the model answers may help a little in combination.
4. **Explainability is the real benefit.** A depth-3 tree using "Clef's p(trouble in 1.5 s)" and "Clairic's
   queue in 10 s" can be read and checked by a person. The big model does the reading; the small tree
   makes a decision you can audit.
5. **Cost:** one Clairic call (about 2,940 tokens, 11.5 s) plus one Clef call (about 2,100 tokens, 7.7 s)
   per state, to get 9 numbers. On Workers AI that is about $0.0012 per state at list prices. The 13 raw
   features cost microseconds.

## What went wrong / limits

- `incident_soon` includes states that are already in trouble (42 of the 97 positives). A state in trouble
  can still have an incident "start" later, which makes the target a bit mixed. E1 also reports the calm
  states alone.
- No confidence intervals for AUC in this script (learning-sized). Treat differences under about 0.05 as
  noise.
- The Clef features come from E1's request, which also contained the "best policy" question. They are
  answered jointly, so the answers may influence each other a little (the joint schema head lets questions
  look at each other).
