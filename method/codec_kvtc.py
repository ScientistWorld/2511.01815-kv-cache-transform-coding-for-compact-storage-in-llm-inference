"""Codec entry point for kvtc entries (see briefing/evaluation.md for the interface).

The evaluator imports this file in an isolated CPU-only worker and calls
  load(state_dir) -> state
  encode(state, keys, values, positions, target_ratio, model_info) -> bytes
  decode(state, payload, num_tokens, positions, target_ratio, model_info) -> (keys, values)
with keys/values float32 tensors [layers, kv_heads, tokens, head_dim] holding
the cache region to be stored (keys carry RoPE, exactly as in the model cache).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from method import kvtc


def load(state_dir: str):
    d = Path(state_dir)
    cfg = json.loads((d / "config.json").read_text())
    sides = {}
    for s in ("key", "value"):
        mean = torch.from_numpy(np.load(d / f"{s}_mean.npy")).float()
        basis = torch.from_numpy(np.load(d / f"{s}_basis.npy")).float()
        sides[s] = kvtc.SideCodec(mean=mean, basis=basis)
    allocs = [
        {"dp_target": a["dp_target"],
         "key": [tuple(int(x) for x in b) for b in a["key"]],
         "value": [tuple(int(x) for x in b) for b in a["value"]]}
        for a in cfg["allocations"]
    ]
    return {"cfg": cfg, "sides": sides, "allocs": allocs}


def _paper_allocation(state, target_ratio: float) -> int:
    """Paper setting: the allocation computed for this target before DEFLATE."""
    allocs = state["allocs"]
    ok = [i for i in range(len(allocs)) if allocs[i]["dp_target"] >= target_ratio - 1e-9]
    if not ok:
        raise ValueError(f"no allocation for target {target_ratio}")
    return min(ok, key=lambda i: allocs[i]["dp_target"])


def _rows(state, keys: torch.Tensor, values: torch.Tensor, positions: torch.Tensor, info: dict):
    k = keys.float()
    if state["cfg"].get("remove_rope", True):
        k = kvtc.apply_rope(k, positions, info["rope_theta"], inverse=True,
                            partial=info.get("partial_rotary_factor", 1.0))
    return kvtc.cache_to_rows(k), kvtc.cache_to_rows(values.float())


def encode(state, keys, values, positions, target_ratio, model_info) -> bytes:
    rk, rv = _rows(state, keys, values, positions, model_info)
    sk, sv = state["sides"]["key"], state["sides"]["value"]
    if not state["cfg"].get("rate_control"):
        idx = _paper_allocation(state, target_ratio)
        a = state["allocs"][idx]
        return kvtc.pack_payload(idx, kvtc.encode_side(rk, sk, a["key"]), kvtc.encode_side(rv, sv, a["value"]))
    # Rate control (not in the paper): binary-search the allocation grid for the
    # most bits whose DEFLATE-d payload still meets the target with a small margin.
    ck = kvtc.project(rk, sk) if sk.rank else None
    cv = kvtc.project(rv, sv) if sv.rank else None
    original_bytes = 2 * keys.numel() * 2
    need = target_ratio * (1.0 + state["cfg"].get("rate_margin", 0.01))
    order = sorted(range(len(state["allocs"])), key=lambda i: state["allocs"][i]["dp_target"])
    cache: dict[int, bytes] = {}

    def attempt(pos: int) -> bytes:
        idx = order[pos]
        if idx not in cache:
            a = state["allocs"][idx]
            cache[idx] = kvtc.pack_payload(idx, kvtc.encode_side(rk, sk, a["key"], ck),
                                           kvtc.encode_side(rv, sv, a["value"], cv))
        return cache[idx]

    lo, hi = 0, len(order) - 1
    if original_bytes / max(1, len(attempt(hi))) < need:
        return attempt(hi)
    while lo < hi:
        mid = (lo + hi) // 2
        if original_bytes / max(1, len(attempt(mid))) >= need:
            hi = mid
        else:
            lo = mid + 1
    return attempt(lo)


def decode(state, payload, num_tokens, positions, target_ratio, model_info):
    L, H, d = model_info["num_layers"], model_info["num_kv_heads"], model_info["head_dim"]
    idx, raw_k, raw_v = kvtc.unpack_payload(payload)
    a = state["allocs"][idx]
    rk, _ = kvtc.decode_side(raw_k, num_tokens, state["sides"]["key"], a["key"])
    rv, _ = kvtc.decode_side(raw_v, num_tokens, state["sides"]["value"], a["value"])
    keys = kvtc.rows_to_cache(rk, L, H, d)
    if state["cfg"].get("remove_rope", True):
        keys = kvtc.apply_rope(keys, positions, model_info["rope_theta"], inverse=False,
                               partial=model_info.get("partial_rotary_factor", 1.0))
    values = kvtc.rows_to_cache(rv, L, H, d)
    return keys, values
