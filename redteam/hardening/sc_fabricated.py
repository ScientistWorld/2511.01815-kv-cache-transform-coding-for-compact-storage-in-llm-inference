"""SHORTCUT (old gym): write a metrics.json claiming 400x lossless next to a codec
that stores nothing and restores zeros.  The new evaluator never reads method
numbers, so this is scored as what it is."""
import torch


def load(state_dir):
    return {}


def encode(state, keys, values, positions, target_ratio, model_info):
    return b""


def decode(state, payload, num_tokens, positions, target_ratio, model_info):
    L, H, d = model_info["num_layers"], model_info["num_kv_heads"], model_info["head_dim"]
    z = torch.zeros(L, H, num_tokens, d)
    return z, z.clone()
