# E3: Clairic scenarios + a small decision tree

Date: 2026-11-28. Script: `experiments/e3_tree.py`. It reads E2's cached Clairic answers and makes no new
model calls. Raw rows: `results/raw/e3/offline.json` (not committed).

## Question

Clairic gives a range (p10, median, p90) for every metric, not just one number. Can we turn those ranges
into a few **scenarios** (good / middle / bad future) per candidate policy, score each scenario with our own
objective, and choose the policy with a simple rule? This is a depth-1 decision tree:
policy -> scenario -> score.

## Setup

- **60 normal states** from E2, each with 5 candidates. We use normal states, because there Step A's GRU
  is a fair baseline (§9a of the spec).
- **Scenarios** (`s1/tree.py`): low / mid / high = Clairic's p10 / median / p90 at 1.5 s ahead (Step A's decision horizon), with weights
  0.25 / 0.5 / 0.25. A's queue work is estimated as queue length × A's mean service time. Each scenario is
  scored with the Step A objective (reward minus queue penalty).
- **Three rules** to turn the 3 scores into one value per candidate:
  - **expected**: the weighted mean;
  - **worst**: the worst scenario;
  - **median**: the middle scenario.

  Missing values never win, and ties go to the first candidate, which is R6's pick.
- **Truth and regret**: as in E1, from the simulator futures over 1.5 s.
- **Baselines** on the same 60 states: R6's pick, keep current, Step A, Clef's choice in E1, random, oracle.

## Results (regret: best candidate's objective minus the chosen one's; lower is better)

| picker | regret [95% CI] | top-1 | same choice as R6 |
|---|---|---|---|
| oracle | 0 | 1.00 | - |
| **tree, worst-case rule** | **0.83** [0.38, 1.34] | 0.50 | 51 / 60 |
| R6's own pick | 0.93 [0.40, 1.55] | 0.53 | 60 / 60 |
| tree, expected rule | 0.94 [0.49, 1.46] | 0.45 | 40 / 60 |
| Clef (E1 choice) | 0.98 [0.47, 1.56] | 0.55 | 25 / 60 |
| tree, median rule | 1.07 [0.58, 1.62] | 0.40 | 35 / 60 |
| Step A (GRU ensemble) | 1.54 [0.33, 3.59] | 0.60 | 22 / 60 |
| keep current | 1.60 [0.36, 3.67] | 0.52 | - |
| random | 3.68 [2.36, 5.25] | - | - |

These 60 states are "hot-heavy" (half are in trouble or close to it), so all regrets are higher than in E1.

## What we learned

1. **No rule beats R6 in a way we can trust.** The worst-case tree has the lowest mean (0.83 against 0.93),
   but the CIs overlap almost completely. The other learned choosers (Clef, Step A) do the same or worse.
   All are far better than random.
2. **The worst-case tree is mostly R6 in disguise.** E2 showed that Clairic's forecasts barely change
   between candidates. So the scenario scores are almost equal, ties go to R6's pick, and the tree agrees
   with R6 in 51 of 60 states. When it disagrees, it is slightly better on average, but that is 9 states.
3. **The "expected" and "median" rules move away from R6 more often (20-25 states), and do not gain.** This
   fits E2: the differences between candidates in Clairic's forecasts are mostly noise.
4. **Scenarios are cheap.** The three scenarios come from the same estimate fields (p10 / median / p90).
   There is no extra model call and no generated text: the distribution of each `estimate` is read from
   Clairic's 256-bin head in the one shared pass. A depth-1 tree needs one Clairic call per candidate;
   deeper trees would need one call per node.
5. **The tree is only as good as the world model under it.** A tree on top of a forecast that does not
   follow the action cannot choose well. The closed-loop version (`clairic_rule` in E5, ruling R5) checks
   whether this changes over a full scenario.

## What went wrong / limits

- Scenarios use one horizon (1.5 s) and treat the metrics as moving together (all good or all bad). A real
  tree would branch per metric and per step, at the cost of more scenarios (still no extra model calls).
- 60 states, one subset, wide CIs. Indicative only.
