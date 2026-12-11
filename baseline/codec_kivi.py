"""KIVI-style 2-bit KV quantization baseline (paper App. A.2.1: group size 32, 2-bit
keys and values).  Keys are quantized per channel over groups of 32 consecutive
tokens, values per token over groups of 32 channels; each group stores an fp16
zero point and scale.  Tokens that do not fill a key group stay in fp16 (KIVI's
residual).  No calibration and no entropy coding: about 16 / 3 = 5.3x.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch


def load(state_dir: str):
    cfg_path = Path(state_dir) / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    return {"group": int(cfg.get("group", 32)), "bits": int(cfg.get("bits", 2))}


def _quant(x: torch.Tensor, bits: int, dim: int):
    mn = x.amin(dim=dim, keepdim=True).to(torch.float16).float()
    mx = x.amax(dim=dim, keepdim=True)
    levels = (1 << bits) - 1
    scale = ((mx - mn) / levels).clamp_min(6.1e-5).to(torch.float16).float()
    q = torch.round((x - mn) / scale).clamp_(0, levels).to(torch.uint8)
    return q, mn, scale


def _pack(q: np.ndarray, bits: int) -> bytes:
    flat = q.reshape(-1)
    per = 8 // bits
    pad = (-flat.size) % per
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, np.uint8)])
    flat = flat.reshape(-1, per)
    out = np.zeros(flat.shape[0], np.uint8)
    for k in range(per):
        out |= flat[:, k] << (k * bits)
    return out.tobytes()


def _unpack(buf: bytes, count: int, bits: int) -> np.ndarray:
    arr = np.frombuffer(buf, np.uint8)
    per = 8 // bits
    out = np.empty((arr.size, per), np.uint8)
    for k in range(per):
        out[:, k] = (arr >> (k * bits)) & ((1 << bits) - 1)
    return out.reshape(-1)[:count]


def encode(state, keys, values, positions, target_ratio, model_info) -> bytes:
    G, bits = state["group"], state["bits"]
    L, H, n, d = keys.shape
    nfull = (n // G) * G
    kq, kmn, ksc = _quant(keys[:, :, :nfull].reshape(L, H, nfull // G, G, d), bits, dim=3)
    vq, vmn, vsc = _quant(values.reshape(L, H, n, d // G, G), bits, dim=4)
    parts = [
        struct.pack("<I", n),
        kmn.half().numpy().tobytes(), ksc.half().numpy().tobytes(), _pack(kq.numpy(), bits),
        keys[:, :, nfull:].half().numpy().tobytes(),
        vmn.half().numpy().tobytes(), vsc.half().numpy().tobytes(), _pack(vq.numpy(), bits),
    ]
    return b"".join(parts)


def decode(state, payload, num_tokens, positions, target_ratio, model_info):
    G, bits = state["group"], state["bits"]
    L, H, d = model_info["num_layers"], model_info["num_kv_heads"], model_info["head_dim"]
    (n,) = struct.unpack("<I", payload[:4])
    cur = 4
    nfull = (n // G) * G

    def take(nbytes: int) -> bytes:
        nonlocal cur
        out = payload[cur:cur + nbytes]
        cur += nbytes
        return out

    kshape = (L, H, nfull // G, 1, d)
    kmn = torch.from_numpy(np.frombuffer(take(2 * int(np.prod(kshape))), np.float16).astype(np.float32)).reshape(kshape)
    ksc = torch.from_numpy(np.frombuffer(take(2 * int(np.prod(kshape))), np.float16).astype(np.float32)).reshape(kshape)
    kcount = L * H * nfull * d
    kq = torch.from_numpy(_unpack(take((kcount * bits + 7) // 8), kcount, bits).astype(np.float32))
    k = (kq.reshape(L, H, nfull // G, G, d) * ksc + kmn).reshape(L, H, nfull, d)
    kres = torch.from_numpy(np.frombuffer(take(2 * L * H * (n - nfull) * d), np.float16).astype(np.float32))
    keys = torch.cat([k, kres.reshape(L, H, n - nfull, d)], dim=2)
    vshape = (L, H, n, d // G, 1)
    vmn = torch.from_numpy(np.frombuffer(take(2 * int(np.prod(vshape))), np.float16).astype(np.float32)).reshape(vshape)
    vsc = torch.from_numpy(np.frombuffer(take(2 * int(np.prod(vshape))), np.float16).astype(np.float32)).reshape(vshape)
    vcount = L * H * n * d
    vq = torch.from_numpy(_unpack(take((vcount * bits + 7) // 8), vcount, bits).astype(np.float32))
    values = (vq.reshape(L, H, n, d // G, G) * vsc + vmn).reshape(L, H, n, d)
    return keys, values
