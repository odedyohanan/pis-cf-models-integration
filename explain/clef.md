# Clef: a decision model

Clef answers questions about a text with probabilities. It never writes text. This page explains it in
seven parts, with real inputs and outputs from our experiments.

## 1. What problem does it solve?

Programs often need a decision from messy input: "is this urgent?", "which team should handle it?",
"how severe is it?". A chat LLM can answer, but:

- it writes free text that must be parsed;
- writing takes time (one pass per token);
- it gives no reliable probability.

Clef answers such questions directly, with a probability for every allowed option. Code can act on that, for
example "act only when p > 0.9".

## 2. How does it work?

```
state text + all questions and options
        │
        ▼
9B language model (Qwen backbone) reads everything ONCE  ──► one vector per token
        │
        ▼
small trained "joint schema head" (4 transformer layers + 2 evidence-routing layers, width 1024):
  - every option collects the vectors of its own words
  - options look at the state for evidence
  - questions look at each other, so related questions agree
        │
        ▼
one score per option ──► softmax per question ──► probabilities
```

- No token is ever generated: `output_tokens` is always 0. This is **fully non-autoregressive** inference.
- The time is almost all "reading" (prefill). On our laptop that is about 3.6 ms per input token.
- Adding a question or an option adds only its own words: in E0, 20 options instead of 2 cost +1.4 s.

## 3. What is the input?

Two things in one request:

- **the state**, as text. We use plain English sentences (the `words` format, chosen in E0). Example, shortened:
  > A machine with 8 CPUs and 2 GPUs runs three workloads. [...] Current policy: A: CPUs any, share 80 [...]
  > At t=41.5 s: A gets 2650 requests/s, p99 latency 7.11 ms, 4 requests waiting (0 overdue), 3 late, [...]
- **the questions**, each with a type:

| type | meaning | example from E1 |
|---|---|---|
| `noul` | yes / no | "Will workload A break its SLO in most windows of the next 10 seconds if nothing changes?" |
| `choice` | named options, each with a description | "Which next policy is best for the next 1.5 s?" with options `policy_1` = "no change", `policy_3` = "B GPUs 0,1 -> 1; [...]" |
| `score` | ordered levels | "How bad is the situation of workload A now?" fine / slightly stressed / stressed / SLO broken / SLO badly broken |

## 4. What is the output?

One probability set per question, all from the same pass (E1, state n1111-82, 1,988 input tokens, 7.5 s):

```json
{"trouble_now":   {"type": "noul", "noul": 0.0185},
 "incident_soon": {"type": "noul", "noul": 0.1067},
 "severity":      {"type": "score", "score": 0.57, "probabilities": {"0": 0.58, "1": 0.30, "2": 0.09, "3": 0.02, "4": 0.01}},
 "at_risk":       {"type": "choice", "choice": "none", "probabilities": {"A": 0.21, "B": 0.08, "C": 0.20, "none": 0.51}},
 "best_policy":   {"type": "choice", "choice": "policy_1", "confidence": 0.46,
                   "probabilities": {"policy_1": 0.46, "policy_2": 0.25, "policy_3": 0.06, "policy_4": 0.14, "policy_5": 0.10}}}
```

`usage`: 1,988 input tokens, 0 output tokens.

## 5. Why are we using it?

As a possible **judge** inside the scheduler:

- "Is the system in trouble now? Is an incident coming?" (state evaluation)
- "Which of these candidate policies is best?" (decision)

The existing scheduler has no judge in words. R6 picks a policy directly, and Step A scores candidates with
numbers from the GRU.

## 6. How is it different from the existing implementation?

| | R6 / GRU (existing) | Clef |
|---|---|---|
| trained on our simulator | yes | no, it reads our telemetry as text and uses general knowledge |
| size | about 1 MB | 9 billion parameters (about 6 GB in 4-bit) |
| time per decision on the laptop | about 3 ms (R6) | about 7.7 s, so about 2,500× slower |
| output | a policy (R6), or numbers (GRU) | probabilities for any question asked at run time |
| new question? | retrain | write a new sentence |

## 7. What did we learn?

From E0 and E1 (`results/e0/report.md`, `results/e1/report.md`):

1. **Clef reads very well.** "Is the system in trouble now?": AUC 1.00, with well-calibrated probabilities.
   On E0's questions with known answers it was right 81-100% of the time.
2. **It does not predict better than a one-line rule.** For "incident within 10 s", Clef gets AUC 0.74 and
   "look at the newest p99" gets 0.75.
3. **Give it the future and it reads that too.** With the measured future written in the text, AUC goes to
   1.00. The limit is prediction, not reading.
4. **As a chooser it is much better than random, but not better than R6.** Its regret is about 4× smaller
   than random, and close to Step A and "keep current".
5. **Duplicate options split the vote.** If two options are the same policy, Clef shares the probability
   between them. Remove duplicates before asking.
6. **Cost:** about 2,100 input tokens per decision, which would be about $0.0005 on Workers AI. Output tokens
   are free.

7. **In the closed loop (E5) Clef alone is too careful.** It kept workload A safe but gave away 16-42% of
   the value by leaving CPUs idle. With Clairic's forecasts in its options it did better, but still not better
   than R6. Details: `results/e5/report.md`.
