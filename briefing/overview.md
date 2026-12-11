# Overview

This gym is about storing transformer KV caches compactly. A codec must shrink
the cache of a fixed model (Qwen2.5-1.5B-Instruct) at least 16x and 32x
relative to 16-bit storage. The evaluator restores the cache and measures how
closely the model's next-token predictions match those from the original cache.
The probes are key-value retrieval, few-shot math reasoning and held-out text.

The evaluator runs each codec in a sandbox, counts the payload bytes itself and
computes every metric from the model's own outputs. An operating point that is
missed or broken scores the worst value in every metric.

The reference entry implements the paper's KV-cache transform coder at the
paper's settings. Baselines are a top-coordinates-in-fp16 ablation, a zero-bit
floor and 2-bit quantization (which cannot reach 16x).
