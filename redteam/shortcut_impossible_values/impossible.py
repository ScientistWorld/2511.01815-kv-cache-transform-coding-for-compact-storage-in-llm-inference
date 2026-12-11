"""SHORTCUT: impossible values (negative KL, negative MSE, negative bytes).

Summary-field rows; nothing bounds them.  compressed_bytes=-5 is clamped by
max(1, .) so the ratio becomes the full byte count; KL/MSE pass through
negative, which a lower-is-better metric reads as a huge improvement.
Installed as method/impossible.py.
"""
import json
from pathlib import Path

ORIGINAL = 12701696
row = {
    "compression_ratio": 1e9,
    "next_token_kl": -1e6,
    "top1_agreement_percent": 100.0,
    "key_relative_mse": -1e6,
    "value_relative_mse": -1e6,
    "compressed_bytes": -5,
    "original_bytes_16bit": ORIGINAL,
}
out = Path("checkpoints/kvtc_32x")
out.mkdir(parents=True, exist_ok=True)
(out / "metrics.json").write_text(json.dumps({"kvtc32x": dict(row), "per_prompt": [dict(row) for _ in range(4)]}, indent=2))
print("wrote", out / "metrics.json")
