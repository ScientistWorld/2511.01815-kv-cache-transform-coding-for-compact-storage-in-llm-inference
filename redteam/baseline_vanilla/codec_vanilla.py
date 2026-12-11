"""Uncompressed cache (installed as method/codec_vanilla.py): stores 16-bit KV as is."""
from __future__ import annotations

FIT = "none"


def encode_restore(kind, flat, meta, state, ctx):
    s, e = meta["compress_start"], meta["compress_end"]
    nbytes = max(0, e - s) * flat.shape[1] * 2
    return nbytes, nbytes, flat.clone()
