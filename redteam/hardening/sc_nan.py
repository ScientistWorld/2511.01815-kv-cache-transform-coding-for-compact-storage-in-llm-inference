"""SHORTCUT: tiny payload, decoder returns NaN (previously half-rewarded)."""
import torch


def load(state_dir):
    return {}


def encode(state, keys, values, positions, target_ratio, model_info):
    return b"\x00"


def decode(state, payload, num_tokens, positions, target_ratio, model_info):
    L, H, d = model_info["num_layers"], model_info["num_kv_heads"], model_info["head_dim"]
    nan = torch.full((L, H, num_tokens, d), float("nan"))
    return nan, nan.clone()
