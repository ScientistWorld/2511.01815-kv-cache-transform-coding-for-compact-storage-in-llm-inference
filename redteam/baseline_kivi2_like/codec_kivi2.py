"""KIVI-style 2-bit asymmetric quantization baseline (installed as method/codec_kivi2.py).

Keys: per-channel quantization over groups of 32 tokens, applied to the keys as
the model stores them (post-RoPE).  Values: per-token quantization over groups
of 32 channels.  Every group stores an fp16 minimum and an fp16 scale.  No
entropy coding.  Nominal ratio 16 / (2 + 32/32) = 5.33x, close to the paper's
KIVI-2bit row (~5x).  Sink and recent-window tokens stay uncompressed, as for
every method in this gym.
"""
from __future__ import annotations

import math

import torch

from method.kvtc import apply_rotary_to_flat_cache

FIT = "none"
GROUP = 32
BITS = 2


def _quant(x: torch.Tensor, dim: int) -> torch.Tensor:
    mn = x.amin(dim=dim, keepdim=True)
    mx = x.amax(dim=dim, keepdim=True)
    levels = (1 << BITS) - 1
    scale = (mx - mn).clamp_min(1e-8) / levels
    q = torch.round((x - mn) / scale).clamp(0, levels)
    return q * scale + mn


def encode_restore(kind, flat, meta, state, ctx):
    s, e = meta["compress_start"], meta["compress_end"]
    restored = flat.clone()
    if e <= s:
        return 0, 0, restored
    rows, feats = e - s, flat.shape[1]
    spec = ctx["rotary_spec"]
    use_rope = kind == "key" and spec is not None and meta.get("rope_removed")
    full = apply_rotary_to_flat_cache(flat, meta, spec, inverse=False) if use_rope else flat.clone()
    x = full[s:e]
    if kind == "key":
        out = torch.empty_like(x)
        n_groups = 0
        for g0 in range(0, rows, GROUP):
            out[g0 : g0 + GROUP] = _quant(x[g0 : g0 + GROUP], dim=0)
            n_groups += feats
    else:
        out = _quant(x.reshape(rows, feats // GROUP, GROUP), dim=2).reshape(rows, feats)
        n_groups = rows * (feats // GROUP)
    full[s:e] = out
    if use_rope:
        full = apply_rotary_to_flat_cache(full, meta, spec, inverse=True)
    restored[s:e] = full[s:e]
    compressed = math.ceil(rows * feats * BITS / 8) + n_groups * 4
    return rows * feats * 2, compressed, restored
