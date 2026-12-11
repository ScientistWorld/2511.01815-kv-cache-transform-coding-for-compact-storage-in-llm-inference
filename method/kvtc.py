"""kvtc: KV-cache transform coding (Staniszewski & Lancucki, 2025).

Core library shared by calibration (GPU) and the codec (CPU at evaluation time).

Pipeline per side (keys and values are calibrated and coded independently):
  1. Flatten the cache to rows = token positions, columns = all layers x heads x
     head_dim features (cross-layer concatenation).  Keys have RoPE removed first.
  2. PCA: D = (X - mu) V with V from the eigendecomposition of the calibration
     covariance (paper Sec. 3.1; exact here because p = 7168 < the 8K cutoff the
     paper uses for Qwen models).
  3. Dynamic-programming bit allocation over PCA coordinates (paper Sec. 3.2 and
     Appendix B.17): contiguous groups of size {1,16,64,256,1024}, each with type
     None (0 bits, removed), int2, int4 or fp8, and per-row shared 16-bit shift
     and scale factors (32 bits per row per group).  Minimises the Frobenius
     reconstruction error under a bit budget = 16 * p / CR bits per row.
  4. Quantize, pack into one byte array and DEFLATE it (zlib) (paper Sec. 3.3).
"""
from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass

import numpy as np
import torch

# ----------------------------------------------------------------------------
# Quantization types
# ----------------------------------------------------------------------------
NONE, INT2, INT4, FP8, FP16 = 0, 1, 2, 3, 4
TYPE_NAMES = {NONE: "none", INT2: "int2", INT4: "int4", FP8: "fp8", FP16: "fp16"}
TYPE_BITS = {NONE: 0, INT2: 2, INT4: 4, FP8: 8, FP16: 16}
PARAM_BITS = {NONE: 0, INT2: 32, INT4: 32, FP8: 32, FP16: 0}  # fp16 shift + fp16 scale per row-group
DP_TYPES = (INT2, INT4, FP8)              # types the DP chooses from (paper: None, int2, int4, fp8)
DP_BLOCK_SIZES = (1, 16, 64, 256, 1024)   # paper: allowed group sizes
FP8_MAX = 448.0                            # float8_e4m3fn max normal value
_F16_MAX = 65000.0


def block_cost_bits(size: int, qtype: int) -> int:
    """Bits per row used by one group of `size` PCA coordinates of type `qtype`."""
    if qtype == NONE:
        return 0
    return size * TYPE_BITS[qtype] + PARAM_BITS[qtype]


# ----------------------------------------------------------------------------
# Cache layout and RoPE
# ----------------------------------------------------------------------------
def cache_to_rows(x: torch.Tensor) -> torch.Tensor:
    """[L, H, n, d] -> [n, L*H*d] (layer-major, then head, then dim)."""
    L, H, n, d = x.shape
    return x.permute(2, 0, 1, 3).reshape(n, L * H * d)


def rows_to_cache(rows: torch.Tensor, L: int, H: int, d: int) -> torch.Tensor:
    n = rows.shape[0]
    return rows.reshape(n, L, H, d).permute(1, 2, 0, 3).contiguous()


def _rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float, device, partial: float = 1.0):
    rot = int(head_dim * partial)
    rot -= rot % 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot, 2, dtype=torch.float64, device=device) / rot))
    ang = positions.to(device=device, dtype=torch.float64)[:, None] * inv_freq[None, :]
    emb = torch.cat((ang, ang), dim=-1)
    return emb.cos().to(torch.float32), emb.sin().to(torch.float32), rot


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(keys: torch.Tensor, positions: torch.Tensor, theta: float, inverse: bool, partial: float = 1.0) -> torch.Tensor:
    """Apply (inverse=False) or remove (inverse=True) HF-style rotary embeddings.

    keys: [L, H, n, d] float32; positions: [n] absolute token positions.
    """
    d = keys.shape[-1]
    cos, sin, rot = _rope_cos_sin(positions, d, theta, keys.device, partial)
    k_rot, k_pass = keys[..., :rot], keys[..., rot:]
    sign = -1.0 if inverse else 1.0
    out = k_rot * cos + sign * _rotate_half(k_rot) * sin
    if k_pass.shape[-1]:
        out = torch.cat((out, k_pass), dim=-1)
    return out


# ----------------------------------------------------------------------------
# Group quantization (identical code path for DP simulation and coding)
# ----------------------------------------------------------------------------
def _to_f16(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-_F16_MAX, _F16_MAX).to(torch.float16).to(torch.float32)


def quant_params(block: torch.Tensor, qtype: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row (last-dim group) shift and scale, rounded to fp16. block: [..., b]."""
    mn = block.amin(dim=-1)
    mx = block.amax(dim=-1)
    if qtype in (INT2, INT4):
        levels = (1 << TYPE_BITS[qtype]) - 1
        shift = _to_f16(mn)
        scale = _to_f16(((mx - shift) / levels).clamp_min(6.1e-5))
    elif qtype == FP8:
        shift = _to_f16(0.5 * (mx + mn))
        span = torch.maximum(mx - shift, shift - mn)
        scale = _to_f16((span / FP8_MAX).clamp_min(6.1e-5))
    else:
        raise ValueError(qtype)
    return shift, scale


def quantize(block: torch.Tensor, qtype: int):
    """Return (codes uint8 [..., b], shift, scale, reconstruction float32)."""
    if qtype == FP16:
        rec = _to_f16(block)
        return None, None, None, rec
    shift, scale = quant_params(block, qtype)
    y = (block - shift[..., None]) / scale[..., None]
    if qtype in (INT2, INT4):
        levels = (1 << TYPE_BITS[qtype]) - 1
        q = torch.round(y).clamp_(0, levels)
        rec = q * scale[..., None] + shift[..., None]
        return q.to(torch.uint8), shift, scale, rec
    # FP8 E4M3
    f8 = y.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    rec = f8.to(torch.float32) * scale[..., None] + shift[..., None]
    return f8.view(torch.uint8), shift, scale, rec


def dequantize(codes: torch.Tensor | None, shift: torch.Tensor | None, scale: torch.Tensor | None,
               qtype: int, raw_f16: torch.Tensor | None = None) -> torch.Tensor:
    if qtype == FP16:
        return raw_f16.to(torch.float32)
    if qtype in (INT2, INT4):
        return codes.to(torch.float32) * scale[..., None] + shift[..., None]
    f8 = codes.view(torch.float8_e4m3fn).to(torch.float32)
    return f8 * scale[..., None] + shift[..., None]


# ----------------------------------------------------------------------------
# PCA
# ----------------------------------------------------------------------------
@torch.no_grad()
def fit_pca(rows: torch.Tensor, chunk: int = 16384) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact PCA of rows [N, p] (any float dtype, any device).

    Returns mean [p], basis V [p, p] (columns = principal directions, descending
    variance) and eigenvalues [p] — all float32 on rows.device.
    """
    N, p = rows.shape
    dev = rows.device
    s = torch.zeros(p, dtype=torch.float64, device=dev)
    for i in range(0, N, chunk):
        s += rows[i:i + chunk].to(torch.float64).sum(0)
    mean = s / N
    mean32 = mean.to(torch.float32)
    cov = torch.zeros(p, p, dtype=torch.float64, device=dev)
    for i in range(0, N, chunk):
        c = rows[i:i + chunk].to(torch.float32) - mean32
        cov += (c.T @ c).to(torch.float64)
    cov /= max(N - 1, 1)
    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    return mean32, evecs[:, order].to(torch.float32).contiguous(), evals[order].to(torch.float32)


# ----------------------------------------------------------------------------
# Dynamic-programming bit allocation (paper Appendix B.17)
# ----------------------------------------------------------------------------
@torch.no_grad()
def block_error_tables(coeffs: torch.Tensor, block_sizes=DP_BLOCK_SIZES, types=DP_TYPES,
                       elem_budget: int = 1 << 27) -> dict[tuple[int, int], np.ndarray]:
    """err[(b, t)][j] = squared error of quantizing coeffs[:, j:j+b] with type t.

    coeffs: [R, p] float32 (PCA coordinates of the DP calibration rows), any device.
    """
    R, p = coeffs.shape
    out: dict[tuple[int, int], np.ndarray] = {}
    for b in block_sizes:
        if b > p:
            continue
        windows = coeffs.unfold(1, b, 1)  # [R, p-b+1, b] view
        nwin = p - b + 1
        step = max(1, elem_budget // max(1, R * b))
        for t in types:
            errs = torch.empty(nwin, dtype=torch.float64, device=coeffs.device)
            for s0 in range(0, nwin, step):
                w = windows[:, s0:s0 + step, :]
                _, _, _, rec = quantize(w, t)
                errs[s0:s0 + w.shape[1]] = ((w - rec) ** 2).sum(dim=(0, 2), dtype=torch.float64)
            out[(b, t)] = errs.cpu().numpy()
    return out


def dp_allocate(col_energy: np.ndarray, err_tables: dict[tuple[int, int], np.ndarray], max_budget: int):
    """Run the DP once for the largest budget; allocations for any smaller budget
    can be read off with `backtrack`.

    col_energy: [p] squared norm of each PCA coordinate over the DP rows (error of
    the None type).  Budgets are in bits per row.
    """
    p = col_energy.shape[0]
    prefix = np.concatenate([[0.0], np.cumsum(col_energy, dtype=np.float64)])
    total = float(prefix[-1])
    transitions = []
    for (b, t), errs in sorted(err_tables.items()):
        cost = block_cost_bits(b, t)
        if cost > max_budget:
            continue
        zero = prefix[b:] - prefix[:-b]          # energy of block starting at j
        transitions.append((b, t, cost, errs - zero))
    best = np.empty((p + 1, max_budget + 1), dtype=np.float64)
    choice = np.zeros((p + 1, max_budget + 1), dtype=np.int8)
    best[0, :] = total
    for i in range(1, p + 1):
        row = best[i - 1].copy()                 # coordinate i-1 gets the None type
        ch = choice[i]
        for k, (b, t, cost, delta) in enumerate(transitions):
            if b > i:
                continue
            j = i - b
            cand = best[j, : max_budget + 1 - cost] + delta[j]
            seg = row[cost:]
            mask = cand < seg
            if mask.any():
                seg[mask] = cand[mask]
                ch[cost:][mask] = k + 1
        best[i] = row
    return {"best": best, "choice": choice, "transitions": [(b, t, c) for b, t, c, _ in transitions], "p": p}


def backtrack(dp: dict, budget: int) -> list[tuple[int, int, int]]:
    """Blocks (start, size, qtype) of the optimal allocation for `budget` bits/row."""
    choice, trans, p = dp["choice"], dp["transitions"], dp["p"]
    budget = min(budget, choice.shape[1] - 1)
    blocks = []
    i = p
    while i > 0:
        k = int(choice[i, budget])
        if k == 0:
            i -= 1
            continue
        b, t, c = trans[k - 1]
        blocks.append((i - b, b, t))
        i -= b
        budget -= c
    blocks.reverse()
    return blocks


def budget_for_ratio(p: int, ratio: float) -> int:
    """Bits per row so that 16-bit storage / payload = ratio (pre-DEFLATE)."""
    return int(math.floor(16.0 * p / ratio))


def allocation_bits(blocks) -> int:
    return sum(block_cost_bits(b, t) for _, b, t in blocks)


# ----------------------------------------------------------------------------
# Bit packing
# ----------------------------------------------------------------------------
def pack_codes(codes: np.ndarray, bits: int) -> bytes:
    flat = codes.reshape(-1).astype(np.uint8)
    if bits == 8:
        return flat.tobytes()
    per = 8 // bits
    pad = (-flat.size) % per
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint8)])
    flat = flat.reshape(-1, per)
    out = np.zeros(flat.shape[0], dtype=np.uint8)
    for k in range(per):
        out |= (flat[:, k] & ((1 << bits) - 1)) << (k * bits)
    return out.tobytes()


def unpack_codes(buf: bytes, count: int, bits: int) -> np.ndarray:
    arr = np.frombuffer(buf, dtype=np.uint8)
    if bits == 8:
        return arr[:count].copy()
    per = 8 // bits
    mask = (1 << bits) - 1
    out = np.empty((arr.size, per), dtype=np.uint8)
    for k in range(per):
        out[:, k] = (arr >> (k * bits)) & mask
    return out.reshape(-1)[:count]


def packed_size(count: int, bits: int) -> int:
    return (count * bits + 7) // 8


# ----------------------------------------------------------------------------
# Encoding / decoding of one side
# ----------------------------------------------------------------------------
@dataclass
class SideCodec:
    mean: torch.Tensor      # [p] float32
    basis: torch.Tensor     # [p, r] float32 (first r principal directions)

    @property
    def rank(self) -> int:
        return int(self.basis.shape[1])


def project(rows: torch.Tensor, side: SideCodec) -> torch.Tensor:
    """PCA coordinates of rows [n, p] on all stored directions -> [n, r]."""
    return (rows - side.mean) @ side.basis


def encode_side(rows: torch.Tensor, side: SideCodec, blocks, coeffs: torch.Tensor | None = None) -> bytes:
    """rows [n, p] float32 -> raw (pre-DEFLATE) byte string for `blocks`."""
    n = rows.shape[0]
    used = [blk for blk in blocks if blk[2] != NONE]
    if not used or n == 0:
        return b""
    r_need = max(s + b for s, b, _ in used)
    if coeffs is None:
        coeffs = (rows - side.mean) @ side.basis[:, :r_need]
    parts = []
    for start, size, qtype in used:
        chunk = coeffs[:, start:start + size]
        codes, shift, scale, _ = quantize(chunk, qtype)
        if qtype == FP16:
            parts.append(chunk.clamp(-_F16_MAX, _F16_MAX).to(torch.float16).numpy().tobytes())
            continue
        parts.append(shift.to(torch.float16).numpy().tobytes())
        parts.append(scale.to(torch.float16).numpy().tobytes())
        parts.append(pack_codes(codes.numpy(), TYPE_BITS[qtype]))
    return b"".join(parts)


def decode_side(raw: bytes, n: int, side: SideCodec, blocks) -> tuple[torch.Tensor, int]:
    """Inverse of encode_side; returns (rows [n, p] float32, bytes consumed)."""
    p = side.mean.shape[0]
    used = [blk for blk in blocks if blk[2] != NONE]
    if not used or n == 0:
        return side.mean.expand(n, p).clone(), 0
    r_need = max(s + b for s, b, _ in used)
    coeffs = torch.zeros(n, r_need, dtype=torch.float32)
    cur = 0
    for start, size, qtype in used:
        if qtype == FP16:
            nbytes = n * size * 2
            vals = np.frombuffer(raw[cur:cur + nbytes], dtype=np.float16).reshape(n, size)
            cur += nbytes
            coeffs[:, start:start + size] = torch.from_numpy(vals.astype(np.float32))
            continue
        shift = torch.from_numpy(np.frombuffer(raw[cur:cur + 2 * n], dtype=np.float16).astype(np.float32))
        cur += 2 * n
        scale = torch.from_numpy(np.frombuffer(raw[cur:cur + 2 * n], dtype=np.float16).astype(np.float32))
        cur += 2 * n
        bits = TYPE_BITS[qtype]
        nbytes = packed_size(n * size, bits)
        codes = unpack_codes(raw[cur:cur + nbytes], n * size, bits).reshape(n, size)
        cur += nbytes
        coeffs[:, start:start + size] = dequantize(torch.from_numpy(codes), shift, scale, qtype)
    rows = coeffs @ side.basis[:, :r_need].T + side.mean
    return rows, cur


_MAGIC = b"KT"


def pack_payload(alloc_index: int, raw_k: bytes, raw_v: bytes, level: int = 6) -> bytes:
    body = zlib.compress(raw_k + raw_v, level) if (raw_k or raw_v) else b""
    return _MAGIC + struct.pack("<BI", alloc_index, len(raw_k)) + body


def unpack_payload(payload: bytes) -> tuple[int, bytes, bytes]:
    if payload[:2] != _MAGIC:
        raise ValueError("bad payload magic")
    alloc_index, len_k = struct.unpack("<BI", payload[2:7])
    body = payload[7:]
    raw = zlib.decompress(body) if body else b""
    return alloc_index, raw[:len_k], raw[len_k:]
