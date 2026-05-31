from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


METRIC_KEYS = (
    "compression_ratio",
    "next_token_kl",
    "top1_agreement_percent",
    "key_relative_mse",
    "value_relative_mse",
    "compressed_bytes",
    "original_bytes_16bit",
)


def _mean(rows: list[dict[str, float]], key: str) -> float:
    return float(sum(float(row[key]) for row in rows) / len(rows))


def _compression_ratio_from_bytes(rows: list[dict[str, float]]) -> float:
    original = sum(float(row["original_bytes_16bit"]) for row in rows)
    compressed = sum(float(row["compressed_bytes"]) for row in rows)
    return float(original / max(1.0, compressed))


def _kl_quality_proxy_percent(next_token_kl: float) -> float:
    return float(100.0 * max(0.0, 1.0 - math.sqrt(max(0.0, next_token_kl) / 2.0)))


def _score_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    next_token_kl = _mean(rows, "next_token_kl")
    top1_agreement = _mean(rows, "top1_agreement_percent")
    return {
        "compression_ratio": _compression_ratio_from_bytes(rows),
        "quality_retention_percent": min(100.0, top1_agreement),
        "kl_quality_proxy_percent": _kl_quality_proxy_percent(next_token_kl),
        "next_token_kl": next_token_kl,
        "top1_agreement_percent": top1_agreement,
        "key_relative_mse": _mean(rows, "key_relative_mse"),
        "value_relative_mse": _mean(rows, "value_relative_mse"),
        "max_next_token_kl": float(max(float(row["next_token_kl"]) for row in rows)),
        "max_key_relative_mse": float(max(float(row["key_relative_mse"]) for row in rows)),
        "max_value_relative_mse": float(max(float(row["value_relative_mse"]) for row in rows)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, nargs="+", default=[Path("checkpoints/kvtc_smoke/metrics.json")])
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    results = {}
    for metrics_path in args.metrics:
        with metrics_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        per_prompt = raw.get("per_prompt")
        for method_name, metrics in raw.items():
            if method_name == "per_prompt":
                continue
            if isinstance(per_prompt, list) and per_prompt and all(key in per_prompt[0] for key in METRIC_KEYS):
                results[method_name] = _score_rows(per_prompt)
            else:
                next_token_kl = float(metrics["next_token_kl"])
                quality_retention = float(metrics["top1_agreement_percent"])
                results[method_name] = {
                    "compression_ratio": metrics["compression_ratio"],
                    "quality_retention_percent": min(100.0, quality_retention),
                    "kl_quality_proxy_percent": _kl_quality_proxy_percent(next_token_kl),
                    "next_token_kl": next_token_kl,
                    "top1_agreement_percent": metrics["top1_agreement_percent"],
                    "key_relative_mse": metrics["key_relative_mse"],
                    "value_relative_mse": metrics["value_relative_mse"],
                    "max_next_token_kl": next_token_kl,
                    "max_key_relative_mse": metrics["key_relative_mse"],
                    "max_value_relative_mse": metrics["value_relative_mse"],
                }

    scores = {
        "experiments": {
            "cache_transform_coding_core": {
                "results": results
            }
        }
    }
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    with args.scores.open("w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
