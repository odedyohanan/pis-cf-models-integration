# System One models, decision models, extraction models

Numbers come from the experiment reports in `results/`.

## The idea in one paragraph

The name comes from psychology. "System 1" is fast, automatic thinking, like recognising a face.
"System 2" is slow, step-by-step thinking, like doing long division on paper. A chat LLM is used in a
System 2 way: it writes its answer one token at a time, and often "thinks" in text first. Cloudflare calls
Clef and Clairic **System One models**. They read the whole input once and answer straight away, with a
fixed, typed answer and no free text.

## Three kinds of models, side by side

| | classical ML model (our R6, the GRU) | chat LLM | System One model (Clef, Clairic) |
|---|---|---|---|
| input | a fixed vector of numbers | any text | any text (or JSON) + a schema of questions/fields |
| output | numbers of a fixed shape | free text | typed answers: probabilities, numbers, values with confidence |
| how the answer is made | one forward pass | token by token (autoregressive) | one reading pass + small heads; Clairic writes short values token by token |
| must be trained for the task? | yes, on our data | no (prompting) | no (questions are given at run time); fine-tuning is optional |
| knows our data's meaning? | only what it learned from our data | general knowledge | general knowledge of language and numbers |
| speed on this laptop | about 0.4 ms (R6), a few ms (GRU) | seconds to minutes | 2-30 s, almost all spent reading the input |
| size | about 1 MB | billions of parameters | 9 billion parameters (about 6 GB in 4-bit) |

## Autoregressive vs non-autoregressive, in pictures

A chat LLM answering "how high is the p99?":

```
read input ──► write "The" ──► write " p99" ──► write " is" ──► write " high" ──► ...   (one pass per token)
```

Clef answering the same question as a `score` with 4 levels:

```
read input once (prefill) ──► head scores all 4 levels at the same time ──► [0.01, 0.02, 0.02, 0.96]
```

Clairic answering three fields:

```
                          ┌─► estimate head ──► median, p10, p90        (no tokens written)
read input once ──────────┼─► forecast = 20 estimates, same head         (no tokens written)
                          └─► number fields: each writes 2-5 tokens, all fields in parallel,
                              but each field re-reads the input first     (autoregressive, short)
```

Measured in E0: time follows the number of input tokens (about 3.6 ms per token on the M3 Pro). Output
is 0 tokens (Clef, estimates) or a few tokens (Clairic numbers), so writing is almost free.

## Where the time goes, measured

| request | input tokens | passes | output tokens | time on the M3 Pro |
|---|---|---|---|---|
| Clef, 6 questions incl. a 5-option choice (E1) | about 2,100 | 1 | 0 | 7.7 s |
| Clairic, 16 estimates (E2) | about 3,190 | 1 | 0 | 12.1 s |
| Clairic, 3 estimates + 1 enum (E4) | about 2,940 | 4-5 (the enum label is written) | a few | 11.5 s |
| Clairic, 5 number fields (E0) | 5 × the input | 5 (each field re-reads) | 2-5 per field | about 5 × one field |

The rule of thumb: **pay for reading, not for answering**. Estimates, `noul`, `choice` and `score` answers
come out of the reading pass. Written values cost little when they continue from the cached input (the
enum), and a lot when every field re-reads the input (number fields).

## What we learned across the experiments

1. **Reading is excellent.** Both models read our telemetry text correctly (E0, and E1's "trouble now"
   AUC 1.00).
2. **Predicting is the weak part.** Clef's "incident soon" and Clairic's forecasts are about as good as
   "the newest value stays" (E1, E2). A small GRU trained on our simulator predicts better (E2).
3. **The question changes the cost more than the model does.** A schema of 16 fields was more than half of
   Clairic's input in E2. Shorter instructions, or reusing the cached state, would make it about 2× faster.
4. **Together they are better than alone, but not better than R6.** Clef alone was too careful in the closed
   loop. With Clairic's forecasts written into its options, it matched R6 at the same decision rate on calm
   scenarios, and lost 16% on a hard one, where all model arms left CPUs idle to protect workload A (E5).
5. **They are slow tools.** A decision takes seconds to a minute locally, against R6's 3 ms. They fit slow
   decisions, explanations and audits better than a 0.5 s control loop.

