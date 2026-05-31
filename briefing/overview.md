# Overview

This workspace reproduces kvtc, a PCA-based transform coder for transformer KV caches. The method compresses cached keys and values for storage or transfer, then restores them before normal model decoding. The central claim is that large compression ratios are possible while preserving model behavior.

The current implementation runs the actual codec on real Qwen2.5 KV caches and evaluates compression ratio plus restored-cache fidelity. It is structured so future agents can extend the same environment to the paper's full downstream benchmarks.
