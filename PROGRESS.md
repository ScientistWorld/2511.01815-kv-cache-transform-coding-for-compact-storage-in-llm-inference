# Progress

## What Works

- Implemented kvtc calibration and compression/decompression code in `method/`.
- Implemented artifact-only evaluation in `eval/`.
- Added a small tracked prompt set and scripts for a first GPU smoke test.
- `python validate.py --compare` passes with reproduced kvtc scores.
- `scripts/evaluate.sh` works standalone on method artifacts and writes a valid `scoring/scores.json`.
- Added `scripts/method_sweep.sh` to evaluate the same kvtc implementation at multiple compression targets.

## Results

- Compute-node jobs `5d9acf2a-8a8` and `b7e94c79-880` loaded Qwen2.5-1.5B and reached the evaluation step, but exited before writing metrics because modern Transformers rejected the restored legacy tuple cache (`tuple` has no `get_seq_length`).
- Compute-node job `8e929854-bc4` loaded Qwen2.5-1.5B, then was killed by Hive with `Job orphaned: node reassigned to a newer running job` before producing metrics. This was an infrastructure preemption, not a method exception.
- Compute-node job `84541c91-9aa` completed the core smoke reproduction. On Qwen2.5-1.5B-Instruct with 4 evaluation prompts, `kvtc16x` achieved `compression_ratio=81.799`, `quality_retention_percent=100.0`, `next_token_kl=0.165`, `top1_agreement_percent=100.0`, `key_relative_mse=0.0021`, and `value_relative_mse=0.4288`.

## Remaining

- Run the submitted compression-target sweep and inspect whether the fidelity/compression trend is sensible across `kvtc8x`, `kvtc16x`, and `kvtc32x`.
- Extend toward downstream task accuracy if budget remains.

## Issues

- The first reproduction is scaled down to short prompts and a smaller available Qwen2.5 model to fit the initial smoke test.
- Audit on 2026-05-31 found no compute-node scores or logs, so the method still needs to run before any milestone above `none` can be claimed.
- The evaluator initially converted KL to a quality-retention percentage with an arbitrary formula; this was fixed to use directly measured next-token top-1 agreement.
- Jobs `5d9acf2a-8a8` and `b7e94c79-880` exposed a cache API mismatch: `unflatten_cache` returns legacy `((key, value), ...)` tuples, while Qwen2 in the installed Transformers build expects a `Cache` object. `method/run_kvtc_experiment.py` now tries multiple supported conversions: `DynamicCache.from_legacy_cache`, manual `DynamicCache.update`, and patching the original cache object's layer tensors as a template.
- Job `8e929854-bc4` was preempted on a test node. The next submission uses the normal queue and the method runner now emits flushed stage logs for model loading, calibration-cache collection, transform calibration, and evaluation.
- Job `c5dc40d2-5f6` was cancelled during the first sweep setting because it spent more than 40 minutes in key-transform calibration on a one-CPU node. The DP allocator was doing redundant work by recomputing identical block quantization errors for every budget state; it now precomputes candidate transition errors once per coefficient endpoint and uses a bounded budget grid.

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
- Paper: keys are compressed before/without rotary positional distortion. Current job: compresses the cache tensors exposed by Hugging Face for Qwen2.5. The PCA/DP/quantization/DEFLATE computation is preserved, but full RoPE-neutral hooks remain to be added for closer paper parity.
