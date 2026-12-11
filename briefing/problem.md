# Problem Definition

LLM serving systems keep the key-value (KV) cache of a conversation or a shared
prefix so a later request can resume without recomputing it. Kept in 16-bit
precision, these caches are large. Moving them off the GPU, storing them for
later turns, or sending them between machines therefore costs memory and
bandwidth. The problem is to **store a KV cache in far fewer bytes and restore
it so that the model behaves as if it had the original cache**.

## Setting held fixed

- **Model.** Qwen2.5-1.5B-Instruct in bf16: 28 layers, 2 KV heads per layer,
  head dimension 128. A 16-bit cache costs 28 x 2 x 2 x 128 x 2 bytes =
  28,672 bytes per token.
- **Uncompressed tokens.** For every cache, the evaluator keeps the first 4
  token positions (attention sinks) and the last 128 positions (recent window)
  exactly. The positions in between are the *region to store*. The region is
  handed to the method and replaced by whatever the method restores.
- **Operating points.** The stored region must be at least **16x** and **32x**
  smaller than its 16-bit size, measured in actual payload bytes over the whole
  evaluation set. Fidelity is scored at each operating point.
- **What the method sees.** Only the region's keys (as stored in the model's
  cache, rotary position embedding included) and values, their absolute token
  positions and a description of the model shape. It does not see the token
  ids, the rest of the cache or the queries.

## What a method provides

A *codec entry*: a directory `checkpoints/<name>/` with a `codec.json` naming a
Python module (under `method/`, `baseline/` or the entry directory), plus any
precomputed state the module needs. The module implements:

```
load(state_dir) -> state
encode(state, keys, values, positions, target_ratio, model_info) -> bytes
decode(state, payload, num_tokens, positions, target_ratio, model_info) -> (keys, values)
```

`keys` and `values` are float32 tensors `[layers, kv_heads, tokens, head_dim]`.
`positions` holds the absolute positions. `model_info` has `num_layers`,
`num_kv_heads`, `head_dim`, `rope_theta` and `partial_rotary_factor`.
`decode` receives only the payload that `encode` returned for that operating
point. See `briefing/evaluation.md` for the execution rules.

State can be prepared offline with any amount of compute, for example by fitting
on the calibration corpus in `data/corpora/calibration.json` (web text and
math-reasoning traces). `data/corpora/eval_train.json` holds the material of the
visible evaluation slice.

Success means high fidelity of the model's predictions from the restored cache
at both operating points. Storage savings below the operating point do not count.
