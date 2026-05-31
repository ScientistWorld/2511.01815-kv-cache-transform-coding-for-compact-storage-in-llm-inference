from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class QuantBlock:
    start: int
    size: int
    bits: int
    min_value: torch.Tensor | None = None
    scale: torch.Tensor | None = None


@dataclass
class KVTCCalibration:
    mean: torch.Tensor
    basis: torch.Tensor
    blocks: list[QuantBlock]
    original_features: int
    target_compression: float


@dataclass
class EncodedMatrix:
    payload: bytes
    rows: int
    cols: int
    compressed_bytes: int
    uncompressed_bytes_16bit: int
    packed_bytes: int
    blocks: list[QuantBlock]


def _legacy_cache(past_key_values: Any) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    if hasattr(past_key_values, "to_legacy_cache"):
        return tuple(past_key_values.to_legacy_cache())
    return tuple(past_key_values)


def flatten_cache(
    past_key_values: Any,
    kind: str,
    sink_tokens: int,
    window_tokens: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Flatten one side of a KV cache into token rows and concatenated layer/head features."""
    index = 0 if kind == "key" else 1
    legacy = _legacy_cache(past_key_values)
    tensors = [layer[index].detach().to(torch.float32).cpu() for layer in legacy]
    if tensors[0].shape[0] != 1:
        raise ValueError("This reproduction expects batch size 1 for cache flattening.")
    seq_len = tensors[0].shape[2]
    flat_layers = [x[0].permute(1, 0, 2).reshape(seq_len, -1) for x in tensors]
    flat = torch.cat(flat_layers, dim=1).contiguous()
    compress_start = min(sink_tokens, seq_len)
    compress_end = max(compress_start, seq_len - min(window_tokens, seq_len - compress_start))
    meta = {
        "kind": kind,
        "layer_shapes": [tuple(x.shape) for x in tensors],
        "seq_len": seq_len,
        "compress_start": compress_start,
        "compress_end": compress_end,
    }
    return flat, meta


def unflatten_cache(
    flat_key: torch.Tensor,
    flat_value: torch.Tensor,
    key_meta: dict[str, Any],
    value_meta: dict[str, Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    layers = []
    key_offset = 0
    value_offset = 0
    for key_shape, value_shape in zip(key_meta["layer_shapes"], value_meta["layer_shapes"]):
        _, key_heads, seq_len, key_dim = key_shape
        _, value_heads, _, value_dim = value_shape
        key_width = key_heads * key_dim
        value_width = value_heads * value_dim
        key_layer = flat_key[:, key_offset : key_offset + key_width]
        value_layer = flat_value[:, value_offset : value_offset + value_width]
        key_layer = key_layer.reshape(seq_len, key_heads, key_dim).permute(1, 0, 2).unsqueeze(0)
        value_layer = value_layer.reshape(seq_len, value_heads, value_dim).permute(1, 0, 2).unsqueeze(0)
        layers.append((key_layer.to(device=device, dtype=dtype), value_layer.to(device=device, dtype=dtype)))
        key_offset += key_width
        value_offset += value_width
    return tuple(layers)


def _quantize_block(block: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if bits == 0:
        return torch.zeros_like(block), torch.tensor(0.0), torch.tensor(1.0)
    min_value = block.min()
    max_value = block.max()
    levels = (1 << bits) - 1
    scale = (max_value - min_value).clamp_min(1e-8) / levels
    q = torch.round((block - min_value) / scale).clamp(0, levels)
    restored = q * scale + min_value
    return restored, min_value, scale


def _bitpack(values: torch.Tensor, bits: int) -> bytes:
    if bits == 0 or values.numel() == 0:
        return b""
    ints = values.reshape(-1).to(torch.int64).tolist()
    out = bytearray()
    acc = 0
    acc_bits = 0
    mask = (1 << bits) - 1
    for value in ints:
        acc |= (int(value) & mask) << acc_bits
        acc_bits += bits
        while acc_bits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            acc_bits -= 8
    if acc_bits:
        out.append(acc & 0xFF)
    return bytes(out)


def _bitunpack(payload: bytes, count: int, bits: int) -> torch.Tensor:
    if bits == 0 or count == 0:
        return torch.zeros(count, dtype=torch.float32)
    values: list[int] = []
    acc = 0
    acc_bits = 0
    mask = (1 << bits) - 1
    for byte in payload:
        acc |= int(byte) << acc_bits
        acc_bits += 8
        while acc_bits >= bits and len(values) < count:
            values.append(acc & mask)
            acc >>= bits
            acc_bits -= bits
    return torch.tensor(values, dtype=torch.float32)


def _simulate_error(block: torch.Tensor, bits: int) -> float:
    if bits == 0:
        return float((block * block).sum().item())
    restored, _, _ = _quantize_block(block, bits)
    diff = block - restored
    return float((diff * diff).sum().item())


def _dp_allocate(
    coeffs: torch.Tensor,
    original_features: int,
    target_compression: float,
    group_sizes: tuple[int, ...],
    bit_widths: tuple[int, ...],
    max_budget_units: int = 2048,
) -> list[QuantBlock]:
    rows, cols = coeffs.shape
    budget_bits = max(1, int(rows * original_features * 16 / target_compression))
    unit = max(1, rows, math.ceil(budget_bits / max_budget_units))
    budget_units = max(1, budget_bits // unit)
    inf = float("inf")
    best = [[inf] * (budget_units + 1) for _ in range(cols + 1)]
    back: list[list[tuple[int, int, int] | None]] = [[None] * (budget_units + 1) for _ in range(cols + 1)]
    best[0] = [0.0] * (budget_units + 1)
    for i in range(1, cols + 1):
        transitions: list[tuple[int, int, int, float]] = []
        for size in group_sizes:
            if size > i:
                continue
            block = coeffs[:, i - size : i]
            for bits in bit_widths:
                raw_cost = 0 if bits == 0 else rows * size * bits + 32
                cost = math.ceil(raw_cost / unit)
                if cost <= budget_units:
                    transitions.append((size, bits, cost, _simulate_error(block, bits)))
        for budget in range(budget_units + 1):
            if budget > 0 and best[i][budget - 1] < best[i][budget]:
                best[i][budget] = best[i][budget - 1]
                back[i][budget] = back[i][budget - 1]
            for size, bits, cost, error in transitions:
                if cost > budget:
                    continue
                candidate = best[i - size][budget - cost] + error
                if candidate < best[i][budget]:
                    best[i][budget] = candidate
                    back[i][budget] = (size, bits, cost)
    blocks: list[QuantBlock] = []
    i = cols
    budget = min(range(budget_units + 1), key=lambda b: best[cols][b])
    while i > 0:
        step = back[i][budget]
        if step is None:
            blocks.append(QuantBlock(i - 1, 1, 0))
            i -= 1
            continue
        size, bits, cost = step
        blocks.append(QuantBlock(i - size, size, bits))
        i -= size
        budget -= cost
    blocks.reverse()
    return blocks


def calibrate(
    matrices: list[torch.Tensor],
    *,
    rank: int,
    target_compression: float,
    group_sizes: tuple[int, ...] = (1, 16, 64, 256, 1024),
    bit_widths: tuple[int, ...] = (0, 2, 4, 8),
) -> KVTCCalibration:
    data = torch.cat(matrices, dim=0).to(torch.float32)
    mean = data.mean(dim=0)
    centered = data - mean
    max_rank = min(rank, centered.shape[0], centered.shape[1])
    if torch.cuda.is_available() and max_rank < min(centered.shape):
        # The paper uses randomized SVD for calibration.  Using pca_lowrank here
        # keeps larger smoke settings tractable while preserving the PCA step.
        centered_for_pca = centered.to("cuda")
        _, _, basis = torch.pca_lowrank(centered_for_pca, q=max_rank, center=False, niter=4)
        basis = basis.cpu().contiguous()
    else:
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        basis = vh[:max_rank].T.contiguous()
    coeffs = centered @ basis
    blocks = _dp_allocate(coeffs, data.shape[1], target_compression, group_sizes, bit_widths)
    return KVTCCalibration(mean=mean, basis=basis, blocks=blocks, original_features=data.shape[1], target_compression=target_compression)


def encode_matrix(matrix: torch.Tensor, calibration: KVTCCalibration) -> tuple[EncodedMatrix, torch.Tensor]:
    centered = matrix.to(torch.float32) - calibration.mean
    coeffs = centered @ calibration.basis
    restored_coeffs = torch.zeros_like(coeffs)
    packed = bytearray()
    runtime_blocks: list[QuantBlock] = []
    for block in calibration.blocks:
        chunk = coeffs[:, block.start : block.start + block.size]
        if block.bits == 0:
            runtime_blocks.append(QuantBlock(block.start, block.size, 0))
            continue
        min_value = chunk.min()
        max_value = chunk.max()
        levels = (1 << block.bits) - 1
        scale = (max_value - min_value).clamp_min(1e-8) / levels
        q = torch.round((chunk - min_value) / scale).clamp(0, levels)
        restored_coeffs[:, block.start : block.start + block.size] = q * scale + min_value
        packed.extend(_bitpack(q, block.bits))
        runtime_blocks.append(QuantBlock(block.start, block.size, block.bits, min_value.cpu(), scale.cpu()))
    payload = zlib.compress(bytes(packed), level=6)
    restored = restored_coeffs @ calibration.basis.T + calibration.mean
    encoded = EncodedMatrix(
        payload=payload,
        rows=matrix.shape[0],
        cols=matrix.shape[1],
        compressed_bytes=len(payload) + sum(8 for b in runtime_blocks if b.bits > 0),
        uncompressed_bytes_16bit=matrix.numel() * 2,
        packed_bytes=len(packed),
        blocks=runtime_blocks,
    )
    return encoded, restored


def decode_matrix(encoded: EncodedMatrix, calibration: KVTCCalibration) -> torch.Tensor:
    packed = zlib.decompress(encoded.payload)
    cursor = 0
    coeffs = torch.zeros(encoded.rows, calibration.basis.shape[1], dtype=torch.float32)
    for block in encoded.blocks:
        if block.bits == 0:
            continue
        count = encoded.rows * block.size
        byte_count = math.ceil(count * block.bits / 8)
        q = _bitunpack(packed[cursor : cursor + byte_count], count, block.bits).reshape(encoded.rows, block.size)
        cursor += byte_count
        assert block.min_value is not None and block.scale is not None
        coeffs[:, block.start : block.start + block.size] = q * block.scale + block.min_value
    return coeffs @ calibration.basis.T + calibration.mean


def compress_flat_cache(flat: torch.Tensor, meta: dict[str, Any], calibration: KVTCCalibration) -> tuple[EncodedMatrix | None, torch.Tensor]:
    start = meta["compress_start"]
    end = meta["compress_end"]
    restored = flat.clone()
    if end <= start:
        return None, restored
    encoded, restored_middle = encode_matrix(flat[start:end], calibration)
    restored[start:end] = restored_middle
    return encoded, restored
