# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-31 07:40] - core_claim
- Implemented and ran the paper's actual kvtc transform-coding pipeline on real Qwen2.5 KV caches.
- The method calibrates PCA bases for keys and values, uses dynamic-programming bit allocation, quantizes PCA coefficients, applies DEFLATE, restores the KV cache, and decodes from the restored cache.
- Compute-node artifacts show high compression with preserved next-token top-1 behavior on the compact smoke benchmark.
- The reproduction is scaled down from the paper's full benchmark suite and omits full RoPE-neutral key hooks, so the honest milestone remains `core_claim`.

### [2026-05-31 07:40] - core_claim
- Audited the implementation and confirmed it is not a surrogate: the code compresses and restores real KV-cache tensors using the paper's transform-coding pipeline.
- Prepared a higher-rank, longer-context sweep to determine whether the workspace can honestly recover `core_claim_plus`.

## Stop Justification
- Not stopped yet. A GPU job is being submitted for the higher-rank, longer-context kvtc sweep.
