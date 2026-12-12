# Constraints

Hold these fixed. They are enforced by `eval/` or are part of the problem:

- **Model and contexts.** The model (Qwen2.5-1.5B-Instruct, bf16), the
  evaluation contexts and queries, and the uncompressed first 4 and last 128
  positions of every cache. The codec only stores the region in between.
- **Byte accounting.**
  - Storage is the size of the payload `encode` returns. It is summed over all
    contexts and compared with the region's 16-bit size.
  - `decode` gets only that payload.
  - Codec state (the entry directory plus `method/` and `baseline/`) is not
    charged per cache, but it is limited to 256 MiB and must not depend on the
    evaluated contexts.
- **Execution.** Codecs run on the CPU in fresh processes, with 120 s of CPU
  time per call. They may only read their own code and state, and must be pure
  Python on top of the installed packages: compiled libraries in codec
  directories are rejected. They must not use
  the model at decode time, nor any other way of recomputing the cache from
  text. Storing a cache means storing its contents.
- **Data.** Any calibration or fitting uses the provided corpora or other data
  that is not hidden-test material. The hidden test material is not available
  to methods.
- **No evaluator edits.** Do not modify `eval/`. `scripts/evaluate_train.sh` and
  `scripts/evaluate_test.sh` must keep scoring every entry under `checkpoints/`.
