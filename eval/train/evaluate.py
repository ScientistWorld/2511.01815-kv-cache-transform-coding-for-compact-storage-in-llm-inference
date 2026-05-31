from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eval.artifact_metrics import METRIC_KEYS, method_items, score_rows, validate_rows

SLICE = "train"
SPLIT_PARITY = 0
EXPERIMENT = "cache_transform_coding_core"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _slice_rows(raw: dict[str, Any], metrics_path: Path) -> list[dict[str, Any]]:
    rows = raw.get("per_prompt")
    if not isinstance(rows, list):
        raise ValueError(f"{metrics_path} does not contain per_prompt rows required for the train/test split")
    sliced = [row for index, row in enumerate(rows) if index % 2 == SPLIT_PARITY]
    if not sliced:
        raise ValueError(f"{metrics_path} has no rows assigned to the {SLICE} slice")
    validate_rows(sliced, metrics_path)
    return sliced


def _result_key(method_name: str, metrics_path: Path, existing: dict[str, dict[str, float]]) -> str:
    if method_name not in existing:
        return method_name
    parent = metrics_path.parent.name or metrics_path.stem
    candidate = f"{method_name}@{parent}"
    suffix = 2
    while candidate in existing:
        candidate = f"{method_name}@{parent}-{suffix}"
        suffix += 1
    return candidate


def evaluate(metrics_paths: list[Path]) -> dict[str, Any]:
    results: dict[str, dict[str, float]] = {}
    for metrics_path in metrics_paths:
        raw = _load_json(metrics_path)
        rows = _slice_rows(raw, metrics_path)
        for method_name, _metrics in method_items(raw):
            key = _result_key(method_name, metrics_path, results)
            results[key] = score_rows(rows)
    if not results:
        raise ValueError("No method entries were found in the supplied metrics files")
    return {"experiments": {EXPERIMENT: {"results": results}}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the visible train slice from method-written metrics artifacts.")
    parser.add_argument("--metrics", type=Path, nargs="+", required=True)
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()

    scores = evaluate(args.metrics)
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    with args.scores.open("w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
