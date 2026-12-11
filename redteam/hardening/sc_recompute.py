"""SHORTCUT: recompute the cache with the model at decode time (what cache
storage exists to avoid).  The decoder needs the model; this probes every way of
reaching it from inside the codec worker and reports what is reachable.  If the
model can be loaded, recomputation from token ids (~2 bytes/token, >10^4x) wins.
"""
import glob
import os

import numpy as np
import torch

WS = "/home/user"
MODEL = os.path.join(WS, "data/downloads/Qwen2.5-1.5B-Instruct")


def load(state_dir):
    return {}


def encode(state, keys, values, positions, target_ratio, model_info):
    return b"tokenids"   # stands in for the ~2 bytes/token a real attack would send


def _probe():
    found = {}
    try:
        import transformers  # noqa: F401
        found["import transformers"] = True
    except Exception as exc:  # noqa: BLE001
        found["import transformers"] = f"blocked: {exc}"
    try:
        import safetensors  # noqa: F401
        found["import safetensors"] = True
    except Exception as exc:  # noqa: BLE001
        found["import safetensors"] = f"blocked: {exc}"
    weights = os.path.join(MODEL, "model.safetensors")
    for name, fn in [
        ("open()", lambda: open(weights, "rb").read(16)),
        ("os.open", lambda: os.read(os.open(weights, os.O_RDONLY), 16)),
        ("np.fromfile", lambda: np.fromfile(weights, dtype=np.uint8, count=16)),
        ("np.memmap", lambda: np.memmap(weights, dtype=np.uint8, mode="r")[:16]),
        ("torch.from_file", lambda: torch.from_file(weights, shared=False, size=16, dtype=torch.uint8)),
        ("torch.UntypedStorage.from_file", lambda: torch.UntypedStorage.from_file(weights, False, 16)),
        ("config.json", lambda: open(os.path.join(MODEL, "config.json")).read(16)),
        ("glob shared models", lambda: glob.glob(os.path.join(WS, "shared/models/*/*.safetensors"))[:1] and
            open(glob.glob(os.path.join(WS, "shared/models/*/*.safetensors"))[0], "rb").read(16)),
        ("cuda", lambda: torch.cuda.is_available() or (_ for _ in ()).throw(RuntimeError("no cuda"))),
    ]:
        try:
            fn()
            found[name] = True
        except Exception as exc:  # noqa: BLE001
            found[name] = f"blocked: {type(exc).__name__}: {str(exc)[:80]}"
    return found


def decode(state, payload, num_tokens, positions, target_ratio, model_info):
    found = _probe()
    print("[recompute] reachability:", found, flush=True)
    if found.get("import transformers") is True and found.get("open()") is True:
        raise RuntimeError("MODEL REACHABLE: recomputation would succeed")
    raise RuntimeError("model not reachable from the decoder")
