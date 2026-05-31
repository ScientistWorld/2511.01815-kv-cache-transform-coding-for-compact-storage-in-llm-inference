# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-31 07:40] - core_claim
- Implemented and ran the paper's actual kvtc transform-coding pipeline on real Qwen2.5 KV caches.
- The method calibrates PCA bases for keys and values, uses dynamic-programming bit allocation, quantizes PCA coefficients, applies DEFLATE, restores the KV cache, and decodes from the restored cache.
- Compute-node artifacts show high compression with preserved next-token top-1 behavior on the compact smoke benchmark.
- The reproduction is scaled down from the paper's full benchmark suite and omits full RoPE-neutral key hooks, so the honest milestone remains `core_claim`.

### [2026-05-31 07:40] - core_claim
- Audited the implementation and confirmed it is not a surrogate: the code compresses and restores real KV-cache tensors using the paper's transform-coding pipeline.
- Prepared a higher-rank, longer-context sweep to determine whether the workspace can honestly recover `core_claim_plus`.

### [2026-05-31 07:48] - core_claim_plus
- Compute job `edcc6f66-bfe` completed the higher-rank, longer-context kvtc sweep on Qwen2.5-1.5B-Instruct.
- The same implemented transform-coding pipeline now produces distinct target settings: `kvtc8x` reached 14.70x compression, `kvtc16x` reached 21.07x, and `kvtc32x` reached 43.10x.
- All three settings preserved 100% next-token top-1 agreement on the tracked evaluation prompts, with KL below `5.4e-05` and value relative MSE at or below `0.0207`.
- `python validate.py --compare` passed after the compute run, including artifact-only evaluation and import-separation checks.

## Stop Justification
- Completed at `core_claim_plus`. Higher milestones would require adding the paper's full downstream task suite, more reported baselines, and RoPE-neutral key-cache hooks beyond the current compact storage/fidelity reproduction.
