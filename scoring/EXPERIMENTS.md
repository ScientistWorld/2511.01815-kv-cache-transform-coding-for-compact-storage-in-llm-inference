# Experiments

## kv_storage_16x

Can a KV cache be stored at one sixteenth of its 16-bit size and still give the
model the same behavior? A fixed model's cache is restored from the stored bytes
on held-out contexts of three kinds:
- recalling random values placed in the stored part of the context;
- few-shot math reasoning;
- continuing held-out web and math text.

Fidelity is measured as next-token distribution shift, greedy agreement,
retrieval exact match and perplexity change. A cache that misses the 16x budget
or cannot be decoded scores the worst value.

## kv_storage_32x

The same question at a 32x budget. This is the paper's high-compression regime,
where simple approaches lose most of the stored information and the gap between
good and bad storage schemes is largest.
