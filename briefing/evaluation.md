# Evaluation

This evaluation measures KV cache storage compression independently of any particular compression design. A method is judged by how small its stored cache representation is, how accurately the model performs after the cache is restored, and whether cache reuse improves latency relative to recomputing the prompt.

## Metrics

- **Compression ratio (CR):** Uncompressed 16-bit KV cache bytes divided by encoded cache bytes. Higher is better. Report both the ratio on compressed tokens and, when a sliding uncompressed region is used, the effective ratio including that region.
- **Task score:** The benchmark's native score after restoring and using the compressed cache. GSM8K, MMLU, Lost-in-the-Middle, RULER, NIAH, AIME, LiveCodeBench, and MATH-500 use accuracy or exact-match style metrics; Qasper and several LongBench tasks use F1. Higher is better.
- **Quality drop:** Vanilla uncompressed task score minus compressed-cache task score for the same model and prompt format. Lower is better; negative values mean the compressed run scored higher.
- **Latency:** Cache compression time, cache decompression time, and time-to-first-token under cache reuse compared with full prompt recomputation. Lower latency is better.
- **Storage overhead:** Any per-model or per-setting metadata needed to decode compressed caches. Lower is better and should be reported separately from per-cache bytes.

## Baselines and Targets

Compare against the same model with an uncompressed KV cache as the primary quality baseline. Compression baselines should include simple low-bit cache quantization, token eviction or sparsification, FP8 cache storage where available, and any standard SVD/low-rank cache compressor used in the evaluation environment.

Paper-level target values are recorded in `scoring/reference.json`. The central target is to reach roughly 20x effective compression while keeping average downstream quality close to the vanilla model on the main general-purpose benchmark suite. Stronger submissions should also demonstrate useful behavior at higher compression settings and on reasoning or multi-GPU long-context evaluations.

## Evaluation Protocol

Use identical model weights, tokenizer, prompts, chat templates, decoding limits, and answer extraction for the vanilla and compressed-cache runs. Compression must be applied only to reusable past-cache state; the restored cache must then be used for normal generation by the same model.

For the main general-purpose suite, evaluate Llama 3.1 8B, MN-Minitron 8B, and Mistral NeMo 12B on GSM8K 8-shot CoT, MMLU 4-shot CoT, Qasper 2-shot, Lost-in-the-Middle key-value retrieval, and RULER variable tracking. For reasoning models, evaluate DeepSeek-R1-distilled Qwen2.5 1.5B and 7B on AIME 2024/2025 and LiveCodeBench with the paper's generation limits and sampling settings. For the large-model setting, evaluate Llama 3.3 70B Instruct on MATH-500, NIAH, and Lost-in-the-Middle.

Report stochastic evaluations over the same number of runs as the reference when sampling is used. For deterministic evaluations, use greedy decoding unless the task protocol requires otherwise. Always report compression ratio next to quality, because quality without compression does not measure the benchmark goal.
