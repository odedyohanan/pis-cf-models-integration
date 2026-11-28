# Clairic: an extraction model (draft)

## What problem does it solve?

Getting structured values out of unstructured input. For example: a total from an invoice, a date from an
e-mail, or an *estimate* ("what will this cost?") with an uncertainty range. The answer always comes in the
requested type, with confidence numbers, so code can use it without parsing free text.

## How does it work?

1. The state and a schema built from the requested fields are joined into one token sequence.
2. A 9B language model (Qwen backbone) reads it once.
3. Each field type takes its own route:
   - **`estimate`, `forecast`:** a typed head reads the model's vectors and gives a distribution over 256
     bins between the declared `min` and `max`. That gives a median, p10, p90 (an 80 % interval) and more
     quantiles. **No tokens are written.** A `forecast` with horizon 20 is turned into 20 estimate fields
     ("Forecast X k steps after the last observation"), all read in the same pass.
   - **`number`, `text`, `compute`:** the model writes the value token by token. This part is
     **autoregressive**. A grammar makes sure the output is always valid for the type. All fields write in
     parallel, but each field re-reads the input first, so 5 number fields cost about 5x one.
4. Extra outputs: `confidence`, `p_null` (probability the value is not in the input) and `span` (where in
   the input the value was found).

## Input and output

```json
{"state": "A machine with 8 CPUs ... At t=206 s: A gets 1620 requests/s, p99 latency 41 ms ...",
 "fields": {"a_p99_ms": {"type": "number", "decimals": 1, "instructions": "Workload A's p99 latency in ms in the newest window."}}}
-> {"answers": {"a_p99_ms": {"value": 41.0, "confidence": 0.994, "decoder": "parallel-ar-json-scalar-v1", "tokens": 3, "p_null": 0.0001}}}
```

## Why are we using it?

As a possible **world model**: give it the recent telemetry and a candidate policy, ask for `forecast`
fields of future latency and queue, and compare with what the simulator really does. Also as a
**feature extractor** for small classical models.

## How is it different from the existing implementation?

The GRU world model was trained on our simulator and predicts all 39 telemetry numbers in milliseconds.
Clairic was never trained on our simulator. It predicts only the fields we ask for, with an uncertainty
range, in seconds.

## What did we learn (so far)?

- E0: copying values from the state: 100 % correct. Small arithmetic: poor. Adding three numbers was right
  in only 34-47 % of cases, and its confidence did not warn about it.
- Estimates are cheap: 5 estimates cost almost the same time as 1. Number fields are expensive: 5 cost 5x.
- So later experiments use estimates and forecasts, and never ask Clairic to calculate.
