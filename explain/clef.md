# Clef: a decision model (draft)

## What problem does it solve?

Programs often need a decision from messy input: "is this urgent?", "which team should handle it?",
"how severe is it?". A chat LLM can answer, but it writes free text that must be parsed, takes time to write,
and gives no reliable probability. Clef answers such questions directly, with a probability for every
allowed option, so code can act on the answer (for example: act only when p > 0.9).

## How does it work?

1. The state and all the questions with their options are joined into one token sequence.
2. A 9B language model (Qwen backbone) reads it **once** and gives one vector per token.
3. A small trained head (a 4-layer transformer, see `explain/notes-runtime.md`):
   - for every option, takes the vectors of the option's words;
   - lets the options "look at" the state for evidence;
   - lets the questions look at each other, so they are answered together;
   - gives one score per option.
4. A softmax turns the scores of each question into probabilities.

No token is generated: `output_tokens` is always 0. This is **non-autoregressive** inference.

## Input and output

Question types: `noul` (true/false), `choice` (named options with descriptions), `score` (ordered
levels). A real example from E0 is in `results/e0/report.md` ("A real example").

```json
{"state": "A machine with 8 CPUs ... A p99 latency rose from 6.17 ms to 41 ms ...",
 "questions": {"slo_now": {"type": "noul", "instructions": "Is workload A's p99 latency in the newest window above its 10 ms SLO?"}}}
-> {"answers": {"slo_now": {"type": "noul", "noul": 0.8783}}, "usage": {"input_tokens": 1564, "output_tokens": 0}}
```

## Why are we using it?

As a possible judge in the scheduler: "is the system in trouble?" and "which of these candidate policies is
best?". The existing scheduler has no such judge in words; it scores candidates with numbers from the GRU.

## How is it different from the existing implementation?

R6 and the GRU are small networks trained on our simulator's numbers. Clef was never trained on our
simulator. It reads our telemetry as text and uses general knowledge. It is tens of thousands of times larger and more than
10,000 times slower per decision.

## What did we learn (so far)?

- E0: on simple questions with known answers, Clef was right 81-100 % of the time with the plain-words
  format (100 % on "is the SLO broken?").
- Time grows with input length only: more options or questions cost only their own words (20 options
  instead of 2: +1.4 s).
- About 6 s per call on this laptop; that limits closed-loop use.
