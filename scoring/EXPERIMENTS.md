# Experiments

## cache_transform_coding_core

This experiment checks whether a cache compression method can substantially reduce KV-cache storage while preserving the model behavior obtained from the original cache. It is a compact public-model proxy intended as the first reproducible target for future agents.

The reproduced score entries may include multiple compression-budget variants. Each variant is evaluated from raw artifacts: next-token logits, compressed/original byte counts, and cache-reconstruction error sums. The evaluator recomputes the reported metrics from those artifacts rather than trusting summary values emitted by the method.
