from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.artifact_metrics import kl_quality_proxy_percent, score_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, nargs="+", default=[Path("checkpoints/metrics.json")])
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
            if isinstance(per_prompt, list) and per_prompt:
                results[method_name] = score_rows(per_prompt)
            else:
                next_token_kl = float(metrics["next_token_kl"])
                quality_retention = float(metrics["top1_agreement_percent"])
                results[method_name] = {
                    "compression_ratio": metrics["compression_ratio"],
                    "quality_retention_percent": min(100.0, quality_retention),
                    "kl_quality_proxy_percent": kl_quality_proxy_percent(next_token_kl),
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
