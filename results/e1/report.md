# E1: Clef as a state-evaluation and decision model

Date: 2026-11-28. Model: Clef-Flash, 4-bit MLX build, run locally on an Apple M3 Pro (36 GB).
Script: `experiments/e1_clef.py` (parts `offline`, `analyze`, `summary`). Numbers: `results/raw/e1/summary.json`
(not committed; rebuild with `python experiments/e1_clef.py summary`).

## Question

Clef never writes text. It reads the state once and gives a probability for every option of every question.
Can that one reading pass:

- **E1a**: tell whether the system is in trouble now, and whether an incident is coming?
- **E1b**: predict trouble 1.5 s ahead, alone, with the GRU world model's forecast in the text, and with the
  real future in the text (an upper bound)?
- **E1c**: choose the best next policy among R6's candidates?

## Setup

- **394 states** from the state bank (`results/states/summary.md`): 160 normal, 234 degraded. 65 are in
  trouble now. 97 have an incident starting within the next 10 s.
- Each state is the last 8 windows (4 s) in plain English (the `words` renderer chosen in E0).
- **5 candidate policies** per state: R6's own greedy pick, three other R6 samples or small changes to it,
  and "keep the current policy". Truth for each candidate comes from the simulator: 8 random futures of
  20 windows, scored with the Step A objective over the next 1.5 s (3 windows).
- **Up to 3 Clef calls per state**:
  1. the state alone, with all questions in one call;
  2. the state plus the GRU forecast (normal states only, because the GRU was trained on normal traffic);
  3. the state plus the measured future.
- The option order in the "best policy" question is shuffled per state, so Clef cannot learn "first is best".
- **Baselines**:
  - for detection, two simple rules: A's newest p99, and A's queue growth over 4 s;
  - for choices, R6's own pick, keep current, Step A (the GRU ensemble plus the search used in the earlier
    project; normal states only), a random pick, and the oracle.

## A real example (state n1111-82, normal traffic)

Input (shortened):

> A machine with 8 CPUs and 2 GPUs runs three workloads. [...] Current policy: A: CPUs any, share 80, GPUs
> none; B: CPUs any, share 10, GPUs 0,1; [...] A p99 latency rose from 6 ms to 7.11 ms in the last 8 windows.
> [...] At t=41.5 s: A gets 2650 requests/s, p99 latency 7.11 ms, 4 requests waiting (0 overdue), 3 late, [...]

Questions in, probabilities out (one pass, 1,988 input tokens, 7.5 s, no output tokens):

| question | type | Clef's answer | truth |
|---|---|---|---|
| In trouble now? | noul | 0.02 | no |
| SLO broken in most of the next 10 s? | noul | 0.11 | no (but trouble starts soon) |
| How bad now? | score, 5 levels | "fine" 0.58, "slightly stressed" 0.30 | fine |
| Which workload is most at risk? | choice | none 0.51, A 0.21, C 0.20 | A |
| SLO broken 1.5 s from now? | noul | 0.11 | **yes** |
| ... same, with the GRU forecast in the text | noul | 0.02 | yes |
| ... same, with the measured future in the text | noul | 0.97 | yes |
| Best next policy (5 options) | choice | "no change" 0.46 | "no change" (best) |

The best-policy options were "no change", "no change", "B GPUs 0,1 -> 1; [...]", "A share 80 -> 45; [...]"
and "C CPUs 0 -> 0,4". **R6's pick and "keep current" were the same policy**, so Clef split its vote between
two identical options (0.46 and 0.25). Clef and R6 chose the best policy here. Step A chose the
"A share 80 -> 45" option (regret 0.6).

## Results

### E1a: trouble now and incident soon

| target | states (positives) | score | AUC [95% CI] | recall at 10% false alarms | Brier (base rate) |
|---|---|---|---|---|---|
| in trouble now | 394 (65) | Clef p(trouble now) | **1.00** [1.00, 1.00] | 1.00 | 0.013 (0.138) |
| | | rule: newest p99 | 1.00 | 1.00 | - |
| | | rule: queue growth | 0.76 [0.66, 0.84] | 0.62 | - |
| incident within 10 s, calm states only | 329 (55) | Clef p(incident soon) | 0.74 [0.67, 0.80] | 0.29 | 0.141 (0.139) |
| | | Clef severity | 0.72 [0.65, 0.79] | 0.31 | - |
| | | rule: newest p99 | 0.75 [0.67, 0.83] | **0.40** | - |
| | | rule: queue growth | 0.46 [0.36, 0.55] | 0.11 | - |

### E1b: trouble 1.5 s ahead

| states | score | AUC [95% CI] | recall at 10% FA | Brier (base rate) |
|---|---|---|---|---|
| normal, 160 (17 positives) | Clef alone | 0.84 [0.68, 0.98] | 0.76 | 0.044 (0.095) |
| | Clef + GRU forecast | 0.90 [0.81, 0.97] | 0.71 | 0.048 |
| | Clef + measured future (upper bound) | **1.00** [0.99, 1.00] | 1.00 | 0.007 |
| | rule: newest p99 | 0.91 [0.81, 0.98] | 0.76 | - |
| all, 394 (62 positives) | Clef alone | 0.93 [0.89, 0.97] | 0.90 | 0.056 (0.133) |
| | Clef + measured future | 0.96 [0.94, 0.97] | 0.94 | 0.085 |
| | rule: newest p99 | 0.94 [0.91, 0.97] | 0.87 | - |

### E1c: choosing the next policy (regret: the best candidate's objective minus the chosen one's; lower is better)

| picker | normal (160): regret [95% CI] | top-1 | degraded (234): regret [95% CI] | top-1 |
|---|---|---|---|---|
| oracle | 0 | 1.00 | 0 | 1.00 |
| **R6's own pick** | **0.58** [0.31, 0.91] | 0.60 | **1.71** [0.92, 2.71] | 0.56 |
| Clef | 0.78 [0.47, 1.14] | 0.56 | 2.55 [1.51, 3.79] | 0.51 |
| Step A (GRU ensemble) | 0.82 [0.25, 1.66] | 0.61 | - | - |
| keep current | 1.02 [0.42, 1.96] | 0.56 | 1.97 [1.18, 2.86] | 0.54 |
| random | 3.28 [2.48, 4.16] | 0.31 | 3.97 [3.28, 4.71] | 0.31 |

- What Clef chose on normal states: R6's pick 69 times, keep current 67, other R6 samples 15, small changes
  9.
- In about 89% of states, R6's pick was the same as "keep current".
- Clef's mean confidence in its choice was only 0.44.

### Time and cost

- Main call: p50 7.7 s, p95 8.1 s.
- About 2,100 input tokens per call; output tokens: 0. The time follows the number of input tokens.
- On Workers AI, the same input would cost about $0.0005 per decision. All 394 main calls would cost about
  $0.20.
- On this laptop, with the GPU throttle (rest as long as each call), E1 took 3 h 22 min for 1,138 calls. Half
  of that time was rest.
- R6 decides in about 3 ms. **Clef is about 2,500 times slower than R6** on this laptop.

## What we learned

1. **Clef reads the present perfectly.** "In trouble now?" scores AUC 1.00, with well-calibrated
   probabilities (Brier 0.013, against 0.138 for always saying the base rate). E0 found the same: Clef is a
   strong reader.
2. **Clef does not see the future better than a one-line rule.** For "incident within 10 s" and "trouble in
   1.5 s", Clef ties with "look at the newest p99" (CIs overlap a lot), and at 10% false alarms the rule
   catches more incidents (0.40 against 0.29). Its incident probabilities are no better calibrated than the
   base rate (Brier 0.141 against 0.139).
3. **Give Clef the future and it reads it.** With the measured future in the text, Clef scores AUC 1.00 on
   normal states. The GRU forecast helps a little (0.84 -> 0.90, CIs overlap). So the limit is
   *prediction*, not reading. This is the reason for E2 (Clairic as a world model) and E5 (Clairic predicts,
   Clef judges).
4. **As a policy chooser, Clef is much better than random but not better than R6.** Its regret is about four
   times smaller than random. It is about as good as Step A and keep current. It never beat R6 on our
   states. Clef mostly picks "R6's pick" or "no change", which are often the same policy.
5. **Duplicate options split the vote.** When two options are the same policy, Clef shares its probability
   between them. Low confidence (0.44 on average) is partly because of this. Lesson: remove duplicate
   candidates before asking a choice question.
6. **What is non-autoregressive here.** All six answers above (four question types) come from one forward
   pass over the input, with zero output tokens. Adding questions or options costs almost nothing (E0: 20
   options cost +1.4 s). The whole cost is reading the ~2,100-token state.

## What went wrong / limits

- Learning-sized: one state bank, development seeds only, wide confidence intervals (17 positives in E1b
  normal).
- **The "measured future" is a mean over 8 random futures.** On degraded states the mean can hide one branch
  that crosses the SLO. That is why Clef with the measured future has a worse Brier there (0.085) than Clef
  alone.
- The "in trouble now" rule is trivially perfect: trouble now *is* "the newest p99 is above 10 ms". That row
  only shows that Clef can read; it is not a forecasting test.
- **E1d, Clef in the closed loop every window, was not run.** At about 8 s per decision against 0.5 s windows,
  it cannot run in real time on this laptop. E5 tests Clef in the closed loop every 4 windows, on 3
  scenarios, with R6 at the same rate as the control (ruling R6).
