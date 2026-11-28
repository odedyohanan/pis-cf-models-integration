# State bank

| kind | split | states | problem now | onset within H | R6 greedy best | keep-current best | mean score spread (max - min) | candidates filled by perturbation |
|---|---|---|---|---|---|---|---|---|
| normal | train | 128 | 11 | 2 | 0.62 | 0.57 | 10.163 | 150 |
| normal | test | 32 | 4 | 0 | 0.53 | 0.50 | 11.279 | 39 |
| normal | all | 160 | 15 | 2 | 0.60 | 0.56 | 10.387 | 189 |
| degraded | train | 192 | 41 | 82 | 0.56 | 0.54 | 12.159 | 214 |
| degraded | test | 42 | 9 | 13 | 0.57 | 0.57 | 14.425 | 46 |
| degraded | all | 234 | 50 | 95 | 0.56 | 0.54 | 12.566 | 260 |

Objective: Step A's evaluator score at H = 3 (value/s / 1000 - 40 x p99 overshoot - 8 x A queued work), mean over branches. Ties count as best.

Generated in 1586 s (this run; finished shards are skipped).
