# Targets

Optimize the `cache_transform_coding_core` experiment.

- Increase `compression_ratio` relative to 16-bit KV cache storage.
- Preserve restored-cache behavior: keep `next_token_kl`, `key_relative_mse`, and `value_relative_mse` low.
- Preserve discrete next-token behavior: keep `top1_agreement_percent` and `quality_retention_percent` high.

A valid improvement must improve compression without trivially destroying cache fidelity.
