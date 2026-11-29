# Clairic: an extraction model

Clairic pulls typed values out of a text: numbers, labels, estimates with an uncertainty range. Some field
types are answered in one pass, with no output tokens. Others write a few tokens. This page explains which is
which, in seven parts, with real inputs and outputs from our experiments.

## 1. What problem does it solve?

Getting **structured values** out of unstructured input, for example:

- a total from an invoice;
- a date from an e-mail;
- an *estimate* ("what will this cost?") with an uncertainty range.

The answer always comes in the requested type, with confidence numbers. Code can use it without parsing
free text.

## 2. How does it work?

```
state text + schema built from the requested fields
        │
        ▼
9B language model (Qwen backbone) reads everything ONCE (prefill)
        │
        ├─► estimate / forecast fields ──► typed head: 256 bins between min and max
        │                                  ──► median, p10, p90, mean          (0 tokens written)
        │
        └─► number / text / compute fields ──► each field writes its value token by token,
                                               fields in parallel, a grammar keeps it valid,
                                               but each field re-reads the input first   (autoregressive)
```

- **Non-autoregressive part:** `estimate` and `forecast`. A `forecast` with horizon H is expanded into H
  estimate fields. All of them are read from the same pass. In E2, 16 estimates per call always used
  exactly 1 pass.
- **Autoregressive part:** `number`, `text`, `compute`. A value like "41.0" takes 3 tokens. The fields are
  decoded in parallel, but each one re-reads the input, so 5 number fields cost about 5× one (E0).
- `enum` fields (pick one label) are short and cheap. We used one in E4.
- Extra outputs: `confidence`; `p_null` (the probability that the value is not in the input); `span` (where
  in the input the value was found).

## 3. What is the input?

The state text (the same plain-English telemetry as for Clef) plus a set of fields. Examples we used:

| type | example | experiment |
|---|---|---|
| `number` | "Workload A's p99 latency in ms in the newest window." | E0 (reading back) |
| `compute` | "Sum of the CPU cores used by A, B and C." | E0 (small arithmetic) |
| `estimate` | `{"min": 0.5, "max": 2000, "scale": "log", "unit": "ms"}` "Predict workload A's p99 latency in the window 1.5 s after the newest window, if the next policy below is applied and kept." | E2, E3, E5 |
| `enum` | "Direction of workload A's latency and queue over the shown windows." with values rising / flat / falling | E4 |

For E2 the state ends with one line about the candidate policy, for example:
"Next policy, applied now and kept for the next 10 s: no change: the current policy stays."

## 4. What is the output?

An `estimate` gives a whole distribution (E2, state n1111-82, 3,093 input tokens, 1 pass, 11.9 s):

```json
{"a_p99_ms__3": {"type": "estimate", "median": 6.90, "p10": 5.29, "p90": 8.32, "mean": 7.90,
                 "p_below": 0.001, "p_above": 0.00003}}
```

A `number` field gives a value written in tokens (E0):

```json
{"a_p99_ms": {"value": 41.0, "confidence": 0.994, "tokens": 3, "p_null": 0.0001}}
```

## 5. Why are we using it?

- As a **world model** (E2): given the recent telemetry and a candidate policy, predict the next 10 s.
- As a source of **scenarios** for a small decision tree (E3): the p10 / median / p90 are three possible
  futures.
- As a **feature extractor** for small classical models (E4).
- As the "predict" half of a pipeline where Clef is the "judge" half (E5).

## 6. How is it different from the existing implementation?

| | GRU world model (existing) | Clairic |
|---|---|---|
| trained on our simulator | yes | no |
| predicts | all 39 telemetry numbers, every step | only the fields we ask for |
| uncertainty | from an ensemble of 4 GRUs | from the 256-bin head of each estimate |
| time per forecast on the laptop | milliseconds | about 12 s for 16 estimates |
| needs retraining for a new target | yes | no, add a field |

## 7. What did we learn?

From E0, E2 and E3 (`results/e0/report.md`, `results/e2/report.md`, `results/e3/report.md`):

1. **Copying values is perfect, arithmetic is not.** Reading back a number from the state was 100% right.
   Adding three numbers was right in only 34-47% of cases, and its confidence did not warn about it.
2. **As a world model, Clairic mostly copies the present.** It is about as good as "nothing changes", and
   worse for the queue and B's rate. The GRU, trained on our simulator, is clearly better (about 30% lower
   p99 error at 5-10 s).
3. **The candidate policy barely changes its forecast.** Across candidates, its p99 forecasts spread about
   one third as much as the truth does. So it cannot tell the policies apart well.
4. **Its uncertainty is honest for latency, but not for the queue.** About 80% of true p99 values fall
   inside p10-p90, as they should. For the queue, only 31-53% do.
5. **Incidents that start from a calm-looking state are not predicted.** That is true for the GRU and for
   persistence too.
6. **A scenario tree on top of it (E3) is mostly R6 in disguise.** The forecasts are almost equal across
   candidates, so ties go to R6's pick.
7. **Cost:** more than half of the 3,190 input tokens per call were the schema, not the state. Shorter field
   instructions, or reusing the cached state prefix, would make it about 2× faster.

E4 (features) and E5 (the pipeline) are described in `results/e4/report.md` and `results/e5/report.md`.
