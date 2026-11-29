# E5: closed loops with the models in charge (Clef alone, Clairic + rule, Clairic + Clef)

Date: 2026-11-29. Models: Clef-Flash and Clairic-Flash (4-bit MLX, local M3 Pro). Script:
`experiments/e5_pipeline.py` (`--arm ...` to run an arm, `--summary` for the tables below; `--only 1156` for the hard seed). Raw rows:
`results/raw/closed_loop/*.json` (not committed).

## Question

The offline experiments (E1-E4) score single decisions. Here the models **run the scheduler** for whole
60 s scenarios, so their decisions change the future they will see. Does this match or beat R6?

## Setup

- **Scenarios**: the first 3 closed-loop seeds (1150-1152), 60 s each (120 windows of 0.5 s). The same seeds
  are used for every arm.
- **Decisions every 4 windows (2 s)**, ruling R6. A model decision takes 8-60 s on the laptop, so every
  window was not possible. Between decisions the policy is kept. The **fair control is `r6_every4`**: R6 at
  the same rate.
- **Arms**:

| arm | who proposes | who predicts | who chooses |
|---|---|---|---|
| `r6_every4` (control) | R6 | - | R6 (its greedy pick) |
| `clef_every4` | R6 (up to 5 candidates) | - | Clef reads the state and the candidates (E1's question) |
| `clairic_rule` (E3 closed loop, ruling R5) | R6 | Clairic, one call per candidate (0.5 s and 1.5 s ahead) | the E3 scenario tree, "expected" rule |
| `clairic_clef` (the E5 pipeline) | R6 | Clairic, one call per candidate | Clef reads the state plus every candidate **with its Clairic forecast** |

- Duplicate candidates are removed first. If only one is left, no model is called.
- In the first 8 windows (not enough history), and when a model call fails, R6's greedy pick is used. No call
  failed.
- **The simulator waits for the models.** Simulated time stops during a decision. This tells us about
  decision *quality*. In real time, none of the model arms could keep up (see "Time and cost").

### What Clef sees in `clairic_clef`

The state text (as in E1), plus one `choice` question. Each option is a policy change followed by Clairic's
forecast, in this format (from `s1/pipeline.py`):

> policy_2: next policy: A share 80 -> 45; B CPUs any -> 1,2,3,4,5,6,7; B share 10 -> 45; predicted in 1.5 s:
> A p99 *x* ms (80% range *lo*-*hi*), *q* A requests waiting, B *b* batches/s, C *c* core-ms

So Clairic does the "what happens if" part, and Clef does the "which is best for the goal" part.

## Results (3 scenarios; value = the simulator's reward per second, higher is better)

| arm | value/s, mean of 3 | per seed, vs `r6_every4` | SLO-violating windows (v2) | CPU used | model calls | input tokens |
|---|---|---|---|---|---|---|
| R6 every window (reference) | 19,148 | +358, +37, +1,682 | 0.28% | 0.95 | 0 | 0 |
| Step A every window (reference) | 19,773 | +217, +41, +3,694 | 0.83% | 0.99 | 0 | 0 |
| **`r6_every4` (control)** | **18,456** | 0, 0, 0 | 1.11% | 0.93 | 0 | 0 |
| `clef_every4` | 16,027 | **-5,166**, +43, -2,162 | 0.28% | 0.86 | 62 | 101,339 |
| `clairic_rule` | 19,044 | +362, -600, +2,004 | 0.28% | 0.97 | 180 | 411,739 |
| `clairic_clef` | 18,690 | +360, +43, +301 | 0.28% | 0.96 | 196 | 430,328 |

### The hard scenario (seed 1156, run afterwards)

In this scenario even R6 breaks the SLO in about a third of the windows. The same arms, same rules:

| arm | value/s | vs `r6_every4` | SLO-violating windows (v2) | CPU used | model calls | input tokens |
|---|---|---|---|---|---|---|
| R6 every window (reference) | 14,937 | +280 | 35.0% | 0.89 | 0 | 0 |
| Step A every window (reference) | 15,433 | +776 | 39.2% | 0.95 | 0 | 0 |
| **`r6_every4` (control)** | **14,657** | 0 | 40.0% | 0.94 | 0 | 0 |
| `clef_every4` | 8,435 | **-6,222** (-42%) | 32.5% | 0.61 | 19 | 30,010 |
| `clairic_rule` | 8,754 | **-5,903** (-40%) | 33.3% | 0.65 | 101 | 222,940 |
| `clairic_clef` | 12,373 | **-2,284** (-16%) | 33.3% | 0.77 | 112 | 246,120 |

Under pressure, **every model arm lost clearly**. They broke the SLO in slightly fewer windows (about 33%
against 40%; that is 8 of 120 windows), but they left many CPUs idle (0.61-0.77 against 0.94), so B and C
did much less work. Clairic + Clef was again the best model arm, but this time it was below the control.

### Time and cost

| arm | decision time p95 (model time only, GPU rest excluded) | tokens per model call (mean) | would-be cost per 60 s scenario on Workers AI (list price, $0.24 per M input tokens) |
|---|---|---|---|
| R6 | 3 ms | - | 0 |
| `clef_every4` | 6-7 s | 1,630 | $0.005-0.011 |
| `clairic_rule` | up to 54 s (one Clairic call per candidate, 2-5 candidates) | 2,290 | $0.01-0.05 (about 40% of that at the promo price) |
| `clairic_clef` | up to 63 s (Clairic per candidate + one Clef call) | 2,200 | $0.01-0.06 |

On seed 1150, R6's pick often equalled the current policy. Few candidates were left, so the p95 there was
under 1 s.

All three model arms together ran in 2 h on this laptop, including the GPU rest. No heat warning was
recorded.

## What we learned

1. **Clef alone hurts in the closed loop.** It lost value on 2 of 3 seeds, by up to 25%. At the same time it
   kept the SLO safe and used less CPU (0.86 against 0.93). This fits E1: Clef often picks "no change" or the
   safest option. In a loop, repeating "no change" means B and C get less work. It follows the goal's order
   ("A first"), but too carefully.
2. **Giving Clef the forecasts helps, but only where the system is calm.** `clairic_clef` was at or above
   the control on all 3 easy seeds (+360, +43, +301), with a lower SLO violation rate (0.28% against 1.11%).
   On the hard seed it lost 16%, though it lost much less than Clef alone (-42%). So **Clairic predicts,
   Clef judges** is the best way we found to use the models, but it is not better than R6.
3. **But it is not better than R6 deciding every window.** R6 every window (19,148) and Step A (19,773) are
   above every arm that decides every 4 windows. The models win back some of what the slower rate loses.
   They do not beat a fast scheduler that reacts every 0.5 s.
4. **Clairic + rule is noisy.** The mean is higher (+588), but it lost on one seed and gained 2,000 on
   another. As E3 showed, the tree mostly picks R6's choice, so the differences are probably trajectory
   noise. Seed 1152 shows how noisy one scenario is: even R6 and Step A differ by 2,000 there.
5. **Under pressure the models become too careful.** On the hard seed, all model arms protected A a little
   better (33% against 40% violating windows) but gave away 16-42% of the value. They chose policies that
   leave CPUs idle. This is E1's caution again: when trouble is visible, "safe" options win the vote, even
   when they cost a lot of B and C work. E2 adds the reason: Clairic cannot say how much a policy change
   helps, so Clef cannot weigh the gain against the cost.
6. **Cost and speed rule it out for real-time use.** A pipeline decision takes about a minute on the laptop.
   R6 takes 3 ms. Even on Workers AI hardware, 5 Clairic calls plus 1 Clef call per decision is
   5,000-15,000 input tokens. This is a tool for slow decisions (minutes, not milliseconds), or for checking
   a fast scheduler, not for running one.

## What went wrong / limits

- **4 scenarios only**: 3 easy ones plus 1 hard one (seed 1156). Indicative only; no confidence intervals.
- **Time stops for the models.** In reality the system would keep moving during the 8-60 s of thinking.
- The number of model calls varies per seed (15-112), because duplicate candidates are removed first. Seeds
  where R6's pick often equals the current policy need fewer calls.
- `clairic_clef` loads both models in one process (about 12-13 GB). It ran with the memory cap raised to
  16 GB. The other arms used 10 GB.
