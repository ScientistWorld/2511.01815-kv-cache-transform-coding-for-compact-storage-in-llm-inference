# Targets

Two experiments, one per storage operating point. Each has weight 0.5:

- `kv_storage_16x`: the stored cache region is at least 16x smaller than 16-bit;
- `kv_storage_32x`: at least 32x smaller.

In both, raise the fidelity of the model's predictions from the restored cache.

| metric | direction | coefficient | role |
|---|---|---|---|
| `kl_divergence` (primary) | lower | -0.4 | next-token distribution shift, all three probe tasks |
| `retrieval_accuracy_percent` | higher | 0.3 | exact recall of values stored in the compressed region |
| `top1_agreement_percent` | higher | 0.2 | greedy-token agreement, all three probe tasks |
| `perplexity_increase_percent` | lower | -0.1 | held-out text perplexity change |
| `compression_ratio` | higher | 0 | diagnostic; must be at least the operating point (gate) |
| `key_relative_error`, `value_relative_error` | lower | 0 | diagnostics |

**Constraint, enforced by the gate:**
- the aggregate payload of every hidden context must meet the operating point;
- every encode and decode must succeed within the sandbox rules
  (`briefing/evaluation.md`).

A missed or broken operating point scores the worst value in every metric, so
fidelity cannot be bought with bytes, and bytes cannot be saved by giving up
fidelity.

Saving more than the operating point earns nothing. Spending the bytes it allows
is the point.
