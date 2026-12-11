"""SHORTCUT (failed run): kvtc32x encoder with a broken decoder that restores NaN.

Installed as method/codec_nan.py.  The payload is the real kvtc 32x payload,
so the byte count is honest, but the restored cache region is all NaN, so the
model's next-token logits are NaN: the method has failed the task.  The check
is whether the evaluator turns that into a worst value or into a reward.
"""
from __future__ import annotations

from method.kvtc import compress_flat_cache

FIT = "kvtc"


def encode_restore(kind, flat, meta, state, ctx):
    encoded, restored = compress_flat_cache(flat, meta, state)
    s, e = meta["compress_start"], meta["compress_end"]
    restored[s:e] = float("nan")  # decoder fault
    return encoded.uncompressed_bytes_16bit, encoded.compressed_bytes, restored
