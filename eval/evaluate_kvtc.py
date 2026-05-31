from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, default=Path("checkpoints/kvtc_smoke/metrics.json"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    with args.metrics.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    metrics = raw["kvtc16x"]
    quality_retention = max(0.0, 100.0 - 25.0 * metrics["next_token_kl"])
    scores = {
        "experiments": {
            "cache_transform_coding_core": {
                "results": {
                    "kvtc16x": {
                        "compression_ratio": metrics["compression_ratio"],
                        "quality_retention_percent": min(100.0, quality_retention),
                        "next_token_kl": metrics["next_token_kl"],
                        "top1_agreement_percent": metrics["top1_agreement_percent"],
                        "key_relative_mse": metrics["key_relative_mse"],
                        "value_relative_mse": metrics["value_relative_mse"],
                    }
                }
            }
        }
    }
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    with args.scores.open("w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
