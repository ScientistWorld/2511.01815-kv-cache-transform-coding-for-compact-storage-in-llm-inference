# Evaluation

Evaluation reads method-produced artifact files and writes `scoring/scores.json`. It does not import from `method/`.

The core experiment measures both sides of the task:

- Benefit: compressed-token storage reduction, reported as `compression_ratio` relative to 16-bit KV tensors.
- Constraint: restored-cache fidelity, reported as next-token KL divergence, top-1 logit agreement, and relative MSE of restored key and value tensors. `quality_retention_percent` is a normalized summary used for scoring.

Use identical model weights, tokenizer, prompts, token limits, and cache regions for the uncompressed and compressed-cache runs. Compression must be applied only to reusable past-cache state; the restored cache must then be used for normal generation by the same model.

The packaged benchmark is a compact public-model cache-fidelity proxy designed to fit the available compute budget. Higher-coverage experiments can add larger prompt sets and downstream task suites as separately named experiments while preserving the same artifact interface.
