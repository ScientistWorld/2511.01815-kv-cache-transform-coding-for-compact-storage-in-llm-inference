# Experiments

## cache_transform_coding_core

This experiment checks whether a cache compression method can substantially reduce KV-cache storage while preserving the model behavior obtained from the original cache. It is a compact proxy for the paper's larger downstream benchmark suite and is intended as the first reproducible target for future agents.

The reproduced score entries may include multiple target-compression variants, such as `kvtc8x`, `kvtc16x`, and `kvtc32x`. Each variant is evaluated from method-written artifacts rather than by rerunning the compression inside the evaluator.
