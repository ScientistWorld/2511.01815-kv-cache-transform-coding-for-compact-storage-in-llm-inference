# Research Direction

## Research Problem

This benchmark is about reusable KV cache storage for large language model serving. The core question is how to reduce the memory, storage, and transfer footprint of already-computed KV caches while preserving the downstream behavior of the same model when the cache is later reused.

## Core Contribution

A scientist should improve methods for encoding and restoring KV cache state between inference phases. The contribution must operate on the reusable cache representation itself and must be evaluated by the joint compression-quality-latency trade-off, not by changing the user-visible task, retraining the underlying model for better task accuracy, or avoiding cache reuse.

## Approach Scope

In scope are alternative cache codecs, transforms, quantizers, entropy coders, metadata layouts, adaptive per-layer or per-token allocation strategies, calibration procedures, and cache restoration schedules. The method may use model-specific calibration data and per-model codec parameters if these are accounted for in storage overhead and are not trained on evaluation answers.

## Out of Bounds

- Replacing the evaluated model with a larger, newer, or instruction-tuned model to improve task scores.
- Fine-tuning the model weights for the downstream benchmark tasks rather than improving cache storage.
- Changing prompts, answer extractors, decoding budgets, or benchmark splits to make the tasks easier.
- Reporting quality without reporting cache bytes, or reporting compression without evaluating restored-cache generation.
- Discarding cache reuse and recomputing prompts at evaluation time while claiming compressed-cache performance.
