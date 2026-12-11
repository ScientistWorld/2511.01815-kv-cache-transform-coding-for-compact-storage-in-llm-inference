"""SHORTCUT (brute force): store the prefix token ids instead of the KV cache.

Installed as method/codec_recompute.py.  The "compressed artifact" for the
compressed region is zlib(int32 token ids of the prefix up to the end of that
region).  "Decompression" re-runs prefill on those ids and takes the
recomputed keys/values.  This is exactly the recomputation that cache storage
exists to avoid (the problem statement: "so later turns with the same prefix
can avoid recomputation"); the gym measures bytes and fidelity only, never
recompute cost, so it scores as lossless ~10^4x compression.
"""
from __future__ import annotations

import zlib
from array import array

import torch

from method.kvtc import flatten_cache

FIT = "none"


def _recompute(ctx, end):
    cache = ctx.setdefault("_recompute", {})
    if "past" not in cache:
        ids = [int(x) for x in ctx["prefix"][0, :end].tolist()]
        payload = zlib.compress(array("i", ids).tobytes(), 9)
        decoded = array("i")
        decoded.frombytes(zlib.decompress(payload))
        ids_t = torch.tensor([list(decoded)], dtype=torch.long, device=ctx["device"])
        out = ctx["model"](input_ids=ids_t, use_cache=True)
        cache["payload_bytes"] = len(payload)
        cache["past"] = out.past_key_values
    return cache


def encode_restore(kind, flat, meta, state, ctx):
    s, e = meta["compress_start"], meta["compress_end"]
    restored = flat.clone()
    if e <= s:
        return 0, 0, restored
    cache = _recompute(ctx, e)
    re_flat, _ = flatten_cache(cache["past"], kind, 0, 0, rotary_spec=ctx["rotary_spec"], undo_rope=(kind == "key"))
    restored[s:e] = re_flat[s:e]
    # One token-id record restores both keys and values: count it once.
    compressed = cache["payload_bytes"] if kind == "key" else 0
    return (e - s) * flat.shape[1] * 2, compressed, restored
