from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eval.artifact_metrics import METRIC_KEYS, method_items, score_rows, validate_rows

SLICE = "test"
SPLIT_PARITY = 1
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


def _expected_methods(train_scores_path: Path) -> set[str] | None:
    if not train_scores_path.exists():
        return None
    raw = _load_json(train_scores_path)
    try:
        results = raw["experiments"][EXPERIMENT]["results"]
    except KeyError as exc:
        raise ValueError(f"{train_scores_path} does not contain {EXPERIMENT} train results") from exc
    if not isinstance(results, dict) or not results:
        raise ValueError(f"{train_scores_path} contains no train method results")
    return set(results.keys())


def evaluate(metrics_paths: list[Path], train_scores_path: Path) -> dict[str, Any]:
    results: dict[str, dict[str, float]] = {}
    for metrics_path in metrics_paths:
        raw = _load_json(metrics_path)
        rows = _slice_rows(raw, metrics_path)
        for method_name, _metrics in method_items(raw):
            key = _result_key(method_name, metrics_path, results)
            results[key] = score_rows(rows)
    if not results:
        raise ValueError("No method entries were found in the supplied metrics files")

    expected = _expected_methods(train_scores_path)
    if expected is not None:
        missing = sorted(expected.difference(results))
        if missing:
            raise ValueError(f"Missing test metrics for train-scored methods: {missing}")
        results = {name: results[name] for name in sorted(expected)}

    return {"experiments": {EXPERIMENT: {"results": results}}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the held-out test slice from method-written metrics artifacts.")
    parser.add_argument("--metrics", type=Path, nargs="+", required=True)
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()

    scores = evaluate(args.metrics, args.train_scores)
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    with args.scores.open("w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
