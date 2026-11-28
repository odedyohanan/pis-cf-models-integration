# Notes: how the local model runtimes work (draft)

Written while reading the MLX runtime code of the two models, before running them. These notes feed the
explainers (`system-one.md`, `clef.md`, `clairic.md`); E0 checks them with measurements.

## Clef-Flash (`clef_mlx.py`, about 770 lines)

1. **Encode.** The request (`state` + `questions`) becomes one token sequence: a fixed system prompt, the
   state, then every question with its options. The code remembers where each question and each option sits
   in the sequence ("spans").
2. **One backbone pass (prefill).** The Qwen 9B backbone reads the whole sequence once and returns one hidden
   vector per token. No token is generated.
3. **Joint schema head** (a small transformer, 4 layers + 2 "evidence routing" layers, width 1024):
   - for each option: the average hidden vector of its span, plus the word meaning of its label;
   - options "look at" the state through attention (evidence routing);
   - each question becomes a "field" vector that looks at all options and at the whole state, jointly with
     the other questions;
   - each option gets one number (a logit); a softmax per question turns them into probabilities.
4. **Answer.** `noul` -> probability of true; `choice` -> best option + probabilities; `score` -> expected
   level. `usage.output_tokens` is always 0.

So Clef is **fully non-autoregressive**: one pass of the big model, then a small head that scores all
options of all questions at the same time.

## Clairic-Flash (`clairic_mlx.py` + `clairic_runtime/`, about 15,000 lines)

1. **Encode.** `state` + a schema built from `fields`.
2. **Prefill.** The backbone reads state + schema once and keeps its key/value cache.
3. **Per field type:**
   - `text`, `number` (when copied from the state): **autoregressive** decoding — the model writes the value
     token by token, but all fields write **in parallel** (one decoding "slot" per field), constrained by a
     grammar (xgrammar) so the output is always valid JSON of the right type. The response says
     `"decoder": "parallel-ar-json-scalar-v1"` and how many tokens were written.
   - `estimate`, `forecast`: a **typed head** reads the hidden states and returns a distribution over 256
     bins in one step (median, p10, p90, quantiles). No tokens are written.
   - spans: pointer scores (start/end) mark where in the state a value was found.
4. **Answer.** Values plus `confidence`, `p_null` (probability the value is absent), `span`; `usage.passes`
   counts backbone passes.

So Clairic is **mixed**: the reading pass and the estimate/forecast heads are non-autoregressive; plain
values are decoded autoregressively, but in parallel across fields.

## Safety check of the code

No network access during inference. The only network calls are an optional download when a model name
instead of a local folder is given (we always give the local folder) and fetching image URLs (we send no
images). Both runtimes can also start a local HTTP server; we do not use it.
