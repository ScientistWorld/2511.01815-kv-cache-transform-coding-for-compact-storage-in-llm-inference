# Evaluation

Evaluation reads a method-produced `metrics.json` artifact and writes `scoring/scores.json`. It does not import from `method/`.

The current core experiment measures both sides of the paper's claim:

- Benefit: compressed-token storage reduction, reported as `compression_ratio` relative to 16-bit KV tensors.
- Constraint: restored-cache fidelity, reported as next-token KL divergence, top-1 logit agreement, and relative MSE of restored key and value tensors. `quality_retention_percent` is a normalized summary used for scoring.

Use identical model weights, tokenizer, prompts, token limits, and cache regions for the vanilla and compressed-cache runs. Compression must be applied only to reusable past-cache state; the restored cache must then be used for normal generation by the same model.

The paper's full benchmark protocol evaluates downstream task accuracy and F1 with LM Evaluation Harness and RULER. This first environment uses a smaller public Qwen2.5 model and short prompts so the complete codec can be smoke-tested within the available budget; higher milestones can extend the same scripts to GSM8K, MMLU, Qasper, Lost-in-the-Middle, RULER, AIME, LiveCodeBench, and MATH-500.
