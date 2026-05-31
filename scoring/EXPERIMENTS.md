# Experiment Overview

## general_quality_compression

Measures whether compressed reusable KV caches can support normal model evaluation on a broad mid-sized model suite. The experiment asks whether storage savings come with acceptably small degradation on short reasoning, broad knowledge, paper question answering, key-value retrieval, and synthetic long-context state-tracking tasks.

## reasoning_quality_compression

Measures whether compressed reusable KV caches remain reliable when the model is expected to generate long reasoning traces or code solutions. The experiment is intended to catch failures that may not appear in shorter greedy-decoding evaluations.

## multigpu_long_context

Measures whether the cache-compression objective still holds when a large model's cache is distributed across multiple devices. The experiment checks quality on math and long-context retrieval tasks under a serving configuration closer to large-model deployment.

## cache_reuse_latency

Measures whether storing and restoring a compressed cache improves serving latency compared with recomputing the prompt cache. The experiment treats latency as a required constraint: a smaller cache is not sufficient if restoration is too slow to be useful.
