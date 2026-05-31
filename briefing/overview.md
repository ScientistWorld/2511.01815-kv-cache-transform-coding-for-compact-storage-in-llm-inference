# Overview

- **Paper ID:** 2511.01815
- **Title:** KV Cache Transform Coding for Compact Storage in LLM Inference
- **Domain:** Large language model inference / KV cache compression
- **TL;DR:** The paper proposes kvtc, a post-prefill KV cache storage compressor that reduces cache footprint by roughly 20x while preserving downstream reasoning and long-context accuracy.

## Short Summary

Large language model serving systems can reuse KV caches across turns or shared prompt prefixes, but retained caches consume scarce GPU memory, CPU memory, network bandwidth, and storage. The paper targets the setting where a KV cache is compressed between inference phases, then decompressed before normal attention computation, so model weights and generated outputs should remain as close as possible to an uncompressed run. Its headline claim is that a calibrated transform-coding pipeline can provide high compression ratios while keeping benchmark quality near the vanilla model across math, knowledge, long-context, coding, and reasoning tasks. The paper evaluates models from 1.5B to 70B parameters and reports both quality and serving-latency/memory-transfer benefits.

## Key Results

- On Llama 3.1 8B, MN-Minitron 8B, and Mistral NeMo 12B, the reported 16x setting yields effective compression ratios of about 17-22x on compressed tokens while staying within about one score point of vanilla on GSM8K, MMLU, Qasper, Lost-in-the-Middle, and RULER variable tracking.
- On DeepSeek-R1-distilled Qwen2.5 reasoning models, the 8x setting gives about 9-11x compression with small reported changes on AIME and LiveCodeBench, while the 16x setting begins to show larger coding degradation.
- On Mistral NeMo 12B, the paper reports decompression TTFT of 380 ms for batch 8 / 8K context versus 3098 ms for vanilla cache recomputation, and 208 ms for batch 2 / 16K context versus 1780 ms.
