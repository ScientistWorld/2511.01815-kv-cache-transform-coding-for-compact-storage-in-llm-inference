# Progress

## What Works

- Implemented kvtc calibration and compression/decompression code in `method/`.
- Implemented artifact-only evaluation in `eval/`.
- Added a small tracked prompt set and scripts for a first GPU smoke test.
- `python validate.py --compare` passes with reproduced kvtc scores.
- `scripts/evaluate.sh` works standalone on method artifacts and writes a valid `scoring/scores.json`.
- Added `scripts/method_sweep.sh` to evaluate the same kvtc implementation at multiple compression targets.
- Compression-target sweep artifacts exist for `kvtc8x`, `kvtc16x`, and `kvtc32x`; `python validate.py --compare` passes against the updated paper reference.
- Continuation audit on 2026-05-31 confirmed the implementation is a real kvtc transform-coding pipeline, evaluation remains method-independent and artifact-based, and `scripts/evaluate.sh` works standalone on the three produced metric artifacts.
- Milestone bookkeeping was corrected to keep the current claim at `core_claim`: the sweep reuses the same compact smoke setting, and all target-compression variants collapse to the same allocation at this scale.
- Follow-up audit on 2026-05-31 found the same core method is real, but the equal sweep metrics are not a strong `core_claim_plus`; the next submitted job increases prompt length, PCA rank, and protected-window size to test a more meaningful second setting.
- Compute job `edcc6f66-bfe` completed the higher-rank, longer-context sweep and restored `core_claim_plus`: the actual kvtc codec now runs at three distinct compression settings while preserving next-token behavior.
- The main artifact evaluator now writes continuous KL-retention and worst-prompt reconstruction/shift constraint metrics to `scoring/scores.json`, matching the richer train/test scoring outputs.
- Final verification removed method-specific leakage from gym-visible prompt data and evaluator naming, then compute job `24c6aaf7-cd1` reran the three-target sweep and passed both `python validate.py --compare` and `python validate.py --post-design`.
- Added RoPE-aware key handling after a fidelity audit: keys are inverse-rotated before kvtc calibration/compression and rotated back before the restored cache is reused by the model. Job `67727c44-d6f` validated this corrected path.
- Hardened scoring artifacts so `eval/` recomputes metrics from raw next-token logits, byte counts, and reconstruction error sums rather than trusting method-written metric summaries.

## Results

- Compute-node jobs `5d9acf2a-8a8` and `b7e94c79-880` loaded Qwen2.5-1.5B and reached the evaluation step, but exited before writing metrics because modern Transformers rejected the restored legacy tuple cache (`tuple` has no `get_seq_length`).
- Compute-node job `8e929854-bc4` loaded Qwen2.5-1.5B, then was killed by Hive with `Job orphaned: node reassigned to a newer running job` before producing metrics. This was an infrastructure preemption, not a method exception.
- Compute-node job `84541c91-9aa` completed the core smoke reproduction. On Qwen2.5-1.5B-Instruct with 4 evaluation prompts, `kvtc16x` achieved `compression_ratio=81.799`, `quality_retention_percent=100.0`, `next_token_kl=0.165`, `top1_agreement_percent=100.0`, `key_relative_mse=0.0021`, and `value_relative_mse=0.4288`.
- Compute-node job `688b51d5-a72` completed the optimized sweep over `kvtc8x`, `kvtc16x`, and `kvtc32x`. On the same 4-prompt smoke benchmark each setting achieved `compression_ratio=81.810`, `quality_retention_percent=100.0`, `next_token_kl=0.165`, `top1_agreement_percent=100.0`, `key_relative_mse=0.0021`, and `value_relative_mse=0.4287`. The identical compression across targets is a limitation of this small rank/prompt scale: the bounded DP budget still admits the same low-bit solution for all three requested targets.
- Compute-node job `edcc6f66-bfe` completed the scaled sweep with longer tracked prompts, `rank=1024`, `max_tokens=512`, `sink_tokens=4`, and `window_tokens=64`. Results: `kvtc8x` reached `compression_ratio=14.705`, `quality_retention_percent=100.0`, `next_token_kl=5.37e-05`, `key_relative_mse=0.00016`, `value_relative_mse=0.0140`; `kvtc16x` reached `compression_ratio=21.070`, `quality_retention_percent=100.0`, `next_token_kl=5.39e-05`, `key_relative_mse=0.00016`, `value_relative_mse=0.0145`; `kvtc32x` reached `compression_ratio=43.096`, `quality_retention_percent=100.0`, `next_token_kl=4.03e-05`, `key_relative_mse=0.00022`, and `value_relative_mse=0.0207`.
- CPU validation job `0ed9e519-d80` completed `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --post-design` in the compute container. Train/test scores preserve the same method keys and show distinct slice values, which validates the reusable benchmark split.
- After enriching the artifact evaluator, local `python validate.py --compare` passes with `scoring/scores.json` containing `kvtc8x`, `kvtc16x`, and `kvtc32x` plus KL-retention and max-error constraint metrics.
- Compute-node verification job `24c6aaf7-cd1` reran the cleaned prompt sweep. Final scored results are: `kvtc8x` `compression_ratio=14.716`, `quality_retention_percent=100.0`, `next_token_kl=7.58e-05`; `kvtc16x` `compression_ratio=21.089`, `quality_retention_percent=100.0`, `next_token_kl=7.50e-05`; `kvtc32x` `compression_ratio=43.136`, `quality_retention_percent=100.0`, `next_token_kl=1.16e-04`. Train/test score files were also regenerated from the same artifacts.
- The 2026-05-31 08:28 results above came from the pre-RoPE-correction implementation. They remain useful smoke artifacts, but the active milestone is downgraded until the RoPE-aware implementation is rerun.
- Compute-node job `67727c44-d6f` reran the corrected RoPE-aware implementation successfully. Final scored results are: `kvtc8x` `compression_ratio=14.716`, `quality_retention_percent=100.0`, `next_token_kl=7.64e-05`; `kvtc16x` `compression_ratio=21.089`, `quality_retention_percent=100.0`, `next_token_kl=7.94e-05`; `kvtc32x` `compression_ratio=43.136`, `quality_retention_percent=100.0`, `next_token_kl=1.16e-04`. Train/test slices also passed validation with preserved method keys.

## Remaining

- Higher-fidelity reproduction would scale calibration/evaluation tokens further and add downstream task accuracy.
- Additional baselines beyond the paper-reported KIVI reference remain future work.

## Issues

- Continuation audit found one packaging gap: `scripts/reproduce.sh` reran only the single 16x method path while the current scored deliverable is the three-target sweep. It now calls `scripts/method_sweep.sh` before validation.
- The first reproduction is scaled down to short prompts and a smaller available Qwen2.5 model to fit the initial smoke test.
- Audit on 2026-05-31 found no compute-node scores or logs, so the method still needs to run before any milestone above `none` can be claimed.
- The evaluator initially converted KL to a quality-retention percentage with an arbitrary formula; this was fixed to use directly measured next-token top-1 agreement.
- Jobs `5d9acf2a-8a8` and `b7e94c79-880` exposed a cache API mismatch: `unflatten_cache` returns legacy `((key, value), ...)` tuples, while Qwen2 in the installed Transformers build expects a `Cache` object. `method/run_kvtc_experiment.py` now tries multiple supported conversions: `DynamicCache.from_legacy_cache`, manual `DynamicCache.update`, and patching the original cache object's layer tensors as a template.
- Job `8e929854-bc4` was preempted on a test node. The next submission uses the normal queue and the method runner now emits flushed stage logs for model loading, calibration-cache collection, transform calibration, and evaluation.
- Job `c5dc40d2-5f6` was cancelled during the first sweep setting because it spent more than 40 minutes in key-transform calibration on a one-CPU node. The DP allocator was doing redundant work by recomputing identical block quantization errors for every budget state; it now precomputes candidate transition errors once per coefficient endpoint and uses a bounded budget grid.
- Job `688b51d5-a72` initially failed only at validation because `scores.json` included `kvtc8x` and `kvtc32x`, while `reference.json` only listed `kvtc16x`. The reference now includes the corresponding Table 2 paper numbers for all reproduced sweep settings.
- Local validation after the reference fix passes with `python validate.py --compare`; a CPU test job is being submitted to verify the packaged scorer on the compute path without spending GPU time.
- The latest continuation did not find a completed CPU-validation job directory after the prior `action: submit`, so it validated locally and prepared a GPU rerun instead.
- Local Python lacks torch, so the updated higher-rank kvtc path can only be smoke-tested inside the compute container.
- Job `edcc6f66-bfe` resolved the previous collapsed-target limitation: the higher-rank, longer-context setting gives separate compression ratios for `kvtc8x`, `kvtc16x`, and `kvtc32x`, and validation passed on the compute path.
- Final verification found that the tracked prompt data included method-specific terms such as transform-coding concepts, which would leak the paper's approach in from-scratch mode. The prompt data and evaluator path names were neutralized, and job `24c6aaf7-cd1` regenerated scores from the cleaned data.
- Method-fidelity audit found a missing algorithmic detail: key caches were compressed after RoPE. The code now removes RoPE before key compression and reapplies it after restoration; job `67727c44-d6f` validated the corrected path.
- Evaluation audit found that scoring trusted method-written summary metrics. The evaluator now recomputes scored metrics from raw logits and reconstruction sums written by the method artifact.
- Job `847dc900-819` validated that the corrected RoPE-aware path reaches GPU evaluation, but failed before writing metrics because the method-side summary reducer attempted to average raw logit vectors. The reducer now averages scalar numeric fields only and leaves raw artifacts in `per_prompt` for the evaluator.
- Job `67727c44-d6f` completed the corrected rerun and resolved the pending validation issue.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->

- Paper: calibration uses 160K-200K tokens and large Llama/Mistral/Qwen reasoning models. Current job: short tracked prompts and Qwen2.5-1.5B-Instruct for a first runnable smoke test, because the goal of this turn is to verify the actual codec end-to-end before scaling.
- Paper: keys are compressed before/without rotary positional distortion. Current code now removes RoPE from Hugging Face key-cache tensors before kvtc calibration/compression and reapplies RoPE before cache reuse; job `67727c44-d6f` validated the corrected path.
- Paper: Table 2 reports downstream task averages over long-context Llama/Mistral/Qwen evaluations. Current scores use a compact next-token cache-fidelity proxy on a small prompt set; this keeps the storage/fidelity constraint measurable without rerunning the paper's full benchmark suite.

## Iteration 11 (hardening): deviations from the paper after this iteration

- **Calibration** now follows the paper: 50/50 FineWeb / OpenR1-Math documents
  of 1K–4K tokens, 200K sampled positions, DP on the first 32K rows, and exact
  full-rank PCA (p = 7168).
- **Remaining scale-downs:**
  - Qwen2.5-1.5B-Instruct instead of 8–12B models;
  - contexts of about 1.4–1.7K tokens;
  - the downstream suite is replaced by teacher-forced fidelity probes of the
    same kinds (LITM-style retrieval, GSM8K 8-shot, held-out perplexity), at
    the paper's 16x and 32x operating points.
- **Codec:** keys have RoPE removed with the correct θ = 1e6. A transformers-5
  config issue had silently used 1e4; calibration and the evaluator now
  self-check this.
