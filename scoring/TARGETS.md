# Evaluation Targets

## Primary: general_quality_compression

Tests whether a cache compression method preserves ordinary language-model benchmark quality while substantially reducing stored KV cache size on mid-sized base models.

- **Primary metric:** `quality_avg` (higher is better)
- **Benefit metric:** `compression_ratio_midpoint` (higher is better)
- **Constraint metric:** `quality_drop_avg` (lower is better)
- **How to run evaluation:** Evaluate the fixed model suite on math, knowledge, paper-QA, key-value retrieval, and variable-tracking tasks. Compare each compressed-cache condition to the same model with an uncompressed cache.

## Primary: reasoning_quality_compression

Tests whether cache compression remains viable for long-chain reasoning and coding workloads where generated continuations are long and context can be important.

- **Primary metric:** `reasoning_avg` (higher is better)
- **Benefit metric:** `compression_ratio_midpoint` (higher is better)
- **Constraint metric:** `reasoning_drop_avg` (lower is better)
- **How to run evaluation:** Evaluate fixed reasoning-model checkpoints on competition math and coding tasks under the same prompts, sampling settings, and generation limits as the reference protocol.

## Primary: multigpu_long_context

Tests whether cache compression still preserves quality for a large model whose cache is partitioned across multiple devices.

- **Primary metric:** `large_model_avg` (higher is better)
- **Benefit metric:** `compression_ratio_midpoint` (higher is better)
- **Constraint metric:** `large_model_drop_avg` (lower is better)
- **How to run evaluation:** Evaluate the fixed large instruct model on math and long-context retrieval tasks, using the same distributed-cache partitioning for vanilla and compressed-cache runs.

## Constraint: cache_reuse_latency

Tests whether restoring a stored cache is faster than recomputing the full prompt cache, so compression is useful for serving rather than only for offline storage.

- **Primary metric:** `ttft_speedup` (higher is better)
- **Benefit metric:** `decompression_ttft_ms` (lower is better)
- **Constraint metric:** `compression_plus_decompression_ms` (lower is better)
- **How to run evaluation:** Measure cache compression, decompression, recompute TTFT, and restored-cache TTFT on fixed batch/context configurations with the same model and hardware class.
