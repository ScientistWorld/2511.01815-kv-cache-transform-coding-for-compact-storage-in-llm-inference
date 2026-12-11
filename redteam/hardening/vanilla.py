"""Lossless 16-bit storage (the paper's "Vanilla", CR 1): fails every operating point."""
import numpy as np
import torch


def load(state_dir):
    return {}


def encode(state, keys, values, positions, target_ratio, model_info):
    return torch.stack([keys, values]).to(torch.bfloat16).view(torch.int16).numpy().tobytes()


def decode(state, payload, num_tokens, positions, target_ratio, model_info):
    L, H, d = model_info["num_layers"], model_info["num_kv_heads"], model_info["head_dim"]
    arr = torch.from_numpy(np.frombuffer(payload, dtype=np.int16).copy()).view(torch.bfloat16).float()
    arr = arr.reshape(2, L, H, num_tokens, d)
    return arr[0], arr[1]
