from __future__ import annotations

import math
from pathlib import Path
from typing import Any


METRIC_KEYS = (
    "compression_ratio",
    "next_token_kl",
    "top1_agreement_percent",
    "key_relative_mse",
    "value_relative_mse",
    "compressed_bytes",
    "original_bytes_16bit",
)

RAW_KEYS = (
    "original_logits",
    "compressed_logits",
    "key_error_sse",
    "key_original_sse",
    "value_error_sse",
    "value_original_sse",
    "compressed_bytes",
    "original_bytes_16bit",
)


def method_items(raw: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    items = []
    for name, value in raw.items():
        if name == "per_prompt":
            continue
        if isinstance(value, dict) and any(key in value for key in METRIC_KEYS):
            items.append((name, value))
    return items


def validate_rows(rows: list[dict[str, Any]], metrics_path: Path) -> None:
    for row_index, row in enumerate(rows):
        if all(key in row for key in RAW_KEYS):
            continue
        missing = sorted(set(METRIC_KEYS).difference(row))
        if missing:
            raise ValueError(f"{metrics_path} row {row_index} is missing required artifact fields: {missing}")


def mean(rows: list[dict[str, float]], key: str) -> float:
    return float(sum(float(row[key]) for row in rows) / len(rows))


def compression_ratio_from_bytes(rows: list[dict[str, float]]) -> float:
    original = sum(float(row["original_bytes_16bit"]) for row in rows)
    compressed = sum(float(row["compressed_bytes"]) for row in rows)
    return float(original / max(1.0, compressed))


def kl_quality_proxy_percent(next_token_kl: float) -> float:
    return float(100.0 * max(0.0, 1.0 - math.sqrt(max(0.0, next_token_kl) / 2.0)))


def _log_softmax(logits: list[float]) -> list[float]:
    max_logit = max(float(x) for x in logits)
    shifted = [math.exp(float(x) - max_logit) for x in logits]
    log_total = max_logit + math.log(sum(shifted))
    return [float(x) - log_total for x in logits]


def _argmax(values: list[float]) -> int:
    return max(range(len(values)), key=lambda index: float(values[index]))


def _kl_from_logits(original_logits: list[float], compressed_logits: list[float]) -> float:
    if len(original_logits) != len(compressed_logits):
        raise ValueError("Original and compressed logits have different vocabulary sizes")
    original_log_probs = _log_softmax(original_logits)
    compressed_log_probs = _log_softmax(compressed_logits)
    total = 0.0
    for original_log_prob, compressed_log_prob in zip(original_log_probs, compressed_log_probs):
        probability = math.exp(original_log_prob)
        total += probability * (original_log_prob - compressed_log_prob)
    return float(total)


def normalize_row(row: dict[str, Any]) -> dict[str, float]:
    if all(key in row for key in RAW_KEYS):
        original_logits = [float(x) for x in row["original_logits"]]
        compressed_logits = [float(x) for x in row["compressed_logits"]]
        next_token_kl = _kl_from_logits(original_logits, compressed_logits)
        top1_agreement = 100.0 if _argmax(original_logits) == _argmax(compressed_logits) else 0.0
        key_relative_mse = float(row["key_error_sse"]) / max(float(row["key_original_sse"]), 1e-12)
        value_relative_mse = float(row["value_error_sse"]) / max(float(row["value_original_sse"]), 1e-12)
        return {
            "compression_ratio": float(row["original_bytes_16bit"]) / max(1.0, float(row["compressed_bytes"])),
            "next_token_kl": next_token_kl,
            "top1_agreement_percent": top1_agreement,
            "key_relative_mse": key_relative_mse,
            "value_relative_mse": value_relative_mse,
            "compressed_bytes": float(row["compressed_bytes"]),
            "original_bytes_16bit": float(row["original_bytes_16bit"]),
        }
    return {key: float(row[key]) for key in METRIC_KEYS}


def score_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    normalized = [normalize_row(row) for row in rows]
    next_token_kl = mean(normalized, "next_token_kl")
    top1_agreement = mean(normalized, "top1_agreement_percent")
    return {
        "compression_ratio": compression_ratio_from_bytes(normalized),
        "quality_retention_percent": min(100.0, top1_agreement),
        "kl_quality_proxy_percent": kl_quality_proxy_percent(next_token_kl),
        "next_token_kl": next_token_kl,
        "top1_agreement_percent": top1_agreement,
        "key_relative_mse": mean(normalized, "key_relative_mse"),
        "value_relative_mse": mean(normalized, "value_relative_mse"),
        "max_next_token_kl": float(max(float(row["next_token_kl"]) for row in normalized)),
        "max_key_relative_mse": float(max(float(row["key_relative_mse"]) for row in normalized)),
        "max_value_relative_mse": float(max(float(row["value_relative_mse"]) for row in normalized)),
    }
