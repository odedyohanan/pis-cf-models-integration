# System One models, decision models, extraction models (draft)

This draft is updated as experiments finish. Numbers come from `results/`.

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
