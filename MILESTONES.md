# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-31 07:40] - core_claim
- Implemented and ran the paper's actual kvtc transform-coding pipeline on real Qwen2.5 KV caches.
- The method calibrates PCA bases for keys and values, uses dynamic-programming bit allocation, quantizes PCA coefficients, applies DEFLATE, restores the KV cache, and decodes from the restored cache.
- Compute-node artifacts show high compression with preserved next-token top-1 behavior on the compact smoke benchmark.
- The reproduction is scaled down from the paper's full benchmark suite and omits full RoPE-neutral key hooks, so the honest milestone remains `core_claim`.

## Stop Justification
- Not stopped yet. A CPU validation job is being submitted to verify the packaged scorer state.
