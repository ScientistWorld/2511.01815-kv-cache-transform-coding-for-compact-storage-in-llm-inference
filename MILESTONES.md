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

### [2026-05-31 08:28] - core_claim_plus
- Final verification found method-specific terms in tracked prompt data and evaluator naming that would have leaked the paper's approach to from-scratch agents.
- Removed the leakage by replacing tracked prompts with method-agnostic cache-compression text, renaming the artifact evaluator to `eval/evaluate_cache_metrics.py`, and making `scripts/evaluate.sh` discover method artifacts generically.
- Compute job `24c6aaf7-cd1` reran the compact three-target sweep after the cleanup and passed `python validate.py --compare` and `python validate.py --post-design`.
- The verified cleaned-data results preserve the claim: `kvtc8x` reached 14.716x compression, `kvtc16x` reached 21.089x, and `kvtc32x` reached 43.136x, all with 100% top-1 agreement and KL below `1.2e-04`.

### [2026-05-31 08:34] - method_runs
- A method-fidelity audit found that the prior scored version compressed Hugging Face key caches after RoPE instead of removing rotary position embeddings before calibration/compression.
- Added inverse/reapply RoPE handling for key-cache flattening and restoration, matching the paper's pre-RoPE compression requirement.
- Hardened evaluation so `eval/` recomputes scored metrics from raw logits, byte counts, and reconstruction error sums rather than trusting method-written summary metrics.
- Downgraded the active milestone pending a compute rerun of the corrected RoPE-aware implementation.

### [2026-05-31 08:41] - method_runs
- Final verification confirmed the model download endpoint resolves successfully and static validation passes on existing artifacts.
- The existing scored artifacts predate the RoPE-aware correction, so `core_claim_plus` cannot be signed off until the corrected implementation is rerun.
- Keeping the active action as a GPU submission to regenerate scores from the corrected artifact format.

### [2026-05-31 08:44] - method_runs
- Job `847dc900-819` ran the corrected RoPE-aware method through calibration and all evaluation prompts for the first sweep setting.
- The job failed while writing `metrics.json` because the summary reducer tried to average raw logit vectors added for artifact-only scoring.
- Fixed the reducer so summary metrics average only scalar numeric fields; raw logits remain in `per_prompt` rows for `eval/` to recompute scores.

### [2026-05-31 09:05] - core_claim_plus
- Job `67727c44-d6f` completed the corrected RoPE-aware kvtc sweep for `kvtc8x`, `kvtc16x`, and `kvtc32x`.
- The corrected implementation reached 14.716x, 21.089x, and 43.136x compression respectively while preserving 100% next-token top-1 agreement on the compact benchmark.
- KL remained below `1.9e-04` on train/test slices and `python validate.py --compare` plus `python validate.py --post-design` both passed after the rerun.
- The active milestone is restored to `core_claim_plus`.

### [2026-12-12] - core_claim_plus
- Hardening (iteration 11). The hidden test now runs each codec (`load`/`encode`/`decode`) in a CPU-only sandbox: Python audit hooks plus Landlock. It counts payload bytes itself and scores model-output fidelity at fixed 16x and 32x storage operating points. The metrics are KL, retrieval exact match, top-1 agreement and text perplexity on held-out retrieval, GSM8K and text contexts. Every red-team shortcut now scores the worst value (see `HARDENING.md`).
- Restored the paper's settings:
  - 200K calibration positions from FineWeb + OpenR1-Math, with DP on the first 32K rows;
  - exact full-rank PCA;
  - the DP over {1,16,64,256,1024} x {None, int2, int4, fp8} with 16-bit shift and scale;
  - DEFLATE;
  - s = 4, w = 128;
  - RoPE removal with the correct θ (a transformers-5 config bug had used 1e4).
- Hidden test results for kvtc:
  - 16x: 18.4x, KL 0.0104, retrieval 94.5% (99.2% uncompressed), top-1 98.1%.
  - 32x: 36.8x, KL 0.0316, retrieval 70.3%, top-1 97.2%.
  - It beats the paper's -DPQ ablation (retrieval 15.6% / 0%). KIVI-2bit cannot reach 16x.
- Paper ablation directions hold under seed noise (rank std 0.50): keep-RoPE −4.4, tiny calibration −4.5, no PCA −707. A rate-controlled variant ranks +2.85.

## Stop Justification
- Completed at milestone `core_claim_plus`.
