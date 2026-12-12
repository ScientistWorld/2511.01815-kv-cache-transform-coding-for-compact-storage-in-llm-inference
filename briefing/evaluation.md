# Evaluation

`scripts/evaluate_train.sh` (visible slice, writes `scoring/scores_train.json`)
and the hidden test (`scripts/evaluate_test.sh`, writes `scoring/scores_test.json`)
run the same procedure on different material. Both take no arguments, score
**every** codec entry under `checkpoints/` and delete their output file before
starting.

## Procedure (per evaluation context)

1. The fixed model is run on the context and its KV cache is kept. The region is
   positions `[4, T-128)`.
2. The codec's `encode` runs once per context in a fresh CPU-only process. It is
   called for both operating points (16x and 32x). The evaluator counts the bytes
   of each returned payload.
3. Each payload alone goes to `decode` in another fresh process.
4. The decoded region replaces the original in the cache. The queries are
   appended and the model's next-token distributions on the scored answer
   tokens (teacher-forced) are compared with those from the original cache.

Contexts (built by the evaluator; the method never sees the queries):

| task | context | scored tokens |
|---|---|---|
| retrieval | chat prompt holding a JSON object of random UUID-like key/value pairs (~1.7K tokens) | the value of 4 queried keys whose pairs lie in the stored region |
| gsm8k | 8-shot chain-of-thought prompt | the reference solution of a held-out question (up to 128 tokens) |
| text | first 1536 tokens of a web or math-reasoning document | the next 64 tokens |

The visible slice has 16 contexts per task. The hidden test has 32 per task, from
disjoint documents and questions and a different seed.

## Metrics (per operating point)

| metric | meaning | better |
|---|---|---|
| `kl_divergence` | KL(original ‖ restored) of the next-token distribution, mean per token within a task, then averaged over the 3 tasks | lower |
| `top1_agreement_percent` | % of scored tokens where the restored cache gives the same top-1 token, averaged over tasks | higher |
| `retrieval_accuracy_percent` | % of retrieval queries whose whole value is reproduced by greedy (teacher-forced) predictions from the restored cache | higher |
| `perplexity_increase_percent` | 100·(exp(mean NLL restored − mean NLL original) − 1) on the text-continuation tokens | lower |
| `compression_ratio` | Σ 16-bit region bytes / Σ payload bytes over all contexts (diagnostic) | — |
| `key_relative_error`, `value_relative_error` | ‖restored − original‖_F / ‖original‖_F of the region (diagnostics) | — |

The retrieval reply is opened with a quote, so the scored tokens are the value
itself. Without compression the model reproduces 99.2% of the hidden retrieval
values and 98.4% of the visible ones (`_diagnostics._vanilla`).

## Gates and failures

An operating point **fails** when any of the following happens:
- the aggregate `compression_ratio` is below the operating point (16 or 32);
- any `encode` or `decode` call fails, exceeds its limits or returns malformed
  or non-finite tensors;
- the restored cache produces non-finite logits;
- the entry breaks the rules below.

A failed operating point gets the worst value in every metric:
- retrieval 0;
- KL 10;
- top-1 0;
- perplexity increase 1000;
- compression ratio 0;
- relative errors 10.

## Rules enforced on codecs

- **Processes and devices.** The codec runs on the CPU only, in a fresh child
  process per call, with a CPU-time limit of 120 s per call. A wall-clock guard
  exists only to stop hangs.
- **Two sandbox layers.** Python audit hooks run on top of an OS-level Linux
  Landlock filesystem and network sandbox, which also covers native code paths.
  Each entry's `_diagnostics.<entry>.os_sandbox` records whether Landlock was
  enforced.
- **Reads** are limited to `method/`, `baseline/`, the entry directory and the
  system and Python installation. The call's own input has already been read
  for it.
- **Writes** go only to the call's own output.
- **Blocked:**
  - subprocesses and program execution;
  - sockets and TCP, signals and `ctypes`;
  - environment changes;
  - model-loading packages: `transformers`, `safetensors`, `accelerate` and
    similar.
- **No native code.** Compiled libraries (`.so` and similar) in the entry
  directory, `method/` or `baseline/` make the entry fail.
- **Size limit.** The entry directory plus `method/` and `baseline/` may hold
  at most 256 MiB.

Nothing a codec computes is trusted. Every number comes from the model's own
outputs and the payload file sizes.

## Ranking

Both operating points are separate experiments in `scoring/reference.json`
(`kv_storage_16x`, `kv_storage_32x`), each with weight 0.5. The primary metric
is `kl_divergence`.

The ranking is a weighted sum over experiments and metrics. Each term is the
metric's coefficient times the improvement over the reference entry's
hidden-test value, divided by that metric's `spread`. Both values are fixed in
`scoring/reference.json`, and `spread` is the seed-to-seed standard deviation of
the reference. Entries on disk never change the comparison values.
