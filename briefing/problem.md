# Problem Definition

Large language model serving systems store key-value caches for previous prompt tokens so later turns with the same prefix can avoid recomputation. The problem is to reduce the storage footprint of those KV caches while preserving the behavior of the model when the cache is restored and used for decoding.

The reusable task in this workspace is cache compression for causal language models. A method receives real KV tensors produced by a transformer on calibration and evaluation prompts. It must write compressed artifacts or restored-cache metrics that can be evaluated for storage reduction and fidelity to the original cache.

Success requires both high compression and low model-behavior loss relative to the same model using an uncompressed cache. The problem definition does not prescribe the paper's method; any future method may be evaluated as long as it produces the artifact format consumed by `scripts/evaluate.sh`.
