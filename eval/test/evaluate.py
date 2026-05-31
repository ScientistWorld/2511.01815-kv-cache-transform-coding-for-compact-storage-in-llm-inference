from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SLICE = "test"
SPLIT_PARITY = 1
EXPERIMENT = "cache_transform_coding_core"
METRIC_KEYS = (
    "compression_ratio",
    "next_token_kl",
    "top1_agreement_percent",
    "key_relative_mse",
    "value_relative_mse",
    "compressed_bytes",
    "original_bytes_16bit",
)
REQUIRED_ROW_KEYS = set(METRIC_KEYS)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _method_items(raw: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    items = []
    for name, value in raw.items():
        if name == "per_prompt":
            continue
        if isinstance(value, dict) and any(key in value for key in METRIC_KEYS):
            items.append((name, value))
    return items


def _slice_rows(raw: dict[str, Any], metrics_path: Path) -> list[dict[str, float]]:
    rows = raw.get("per_prompt")
    if not isinstance(rows, list):
        raise ValueError(f"{metrics_path} does not contain per_prompt rows required for the train/test split")
    sliced = [row for index, row in enumerate(rows) if index % 2 == SPLIT_PARITY]
    if not sliced:
        raise ValueError(f"{metrics_path} has no rows assigned to the {SLICE} slice")
    for row_index, row in enumerate(sliced):
        missing = sorted(REQUIRED_ROW_KEYS.difference(row))
        if missing:
            raise ValueError(f"{metrics_path} {SLICE} row {row_index} is missing required metrics: {missing}")
    return sliced


def _mean(rows: list[dict[str, float]], key: str) -> float:
    return float(sum(float(row[key]) for row in rows) / len(rows))


def _compression_ratio_from_bytes(rows: list[dict[str, float]]) -> float:
    original = sum(float(row["original_bytes_16bit"]) for row in rows)
    compressed = sum(float(row["compressed_bytes"]) for row in rows)
    return float(original / max(1.0, compressed))


def _compression_accounting_error(rows: list[dict[str, float]]) -> float:
    errors = []
    for row in rows:
        expected = float(row["original_bytes_16bit"]) / max(1.0, float(row["compressed_bytes"]))
        reported = float(row["compression_ratio"])
        errors.append(abs(reported - expected) / max(1.0, expected))
    return float(sum(errors) / len(errors))


def _score_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    top1_agreement = _mean(rows, "top1_agreement_percent")
    return {
        "compression_ratio": _compression_ratio_from_bytes(rows),
        "quality_retention_percent": min(100.0, top1_agreement),
        "next_token_kl": _mean(rows, "next_token_kl"),
        "top1_agreement_percent": top1_agreement,
        "key_relative_mse": _mean(rows, "key_relative_mse"),
        "value_relative_mse": _mean(rows, "value_relative_mse"),
        "max_next_token_kl": float(max(float(row["next_token_kl"]) for row in rows)),
        "min_top1_agreement_percent": float(min(float(row["top1_agreement_percent"]) for row in rows)),
        "max_key_relative_mse": float(max(float(row["key_relative_mse"]) for row in rows)),
        "max_value_relative_mse": float(max(float(row["value_relative_mse"]) for row in rows)),
        "compression_accounting_error": _compression_accounting_error(rows),
    }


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
        for method_name, _metrics in _method_items(raw):
            key = _result_key(method_name, metrics_path, results)
            results[key] = _score_rows(rows)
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
