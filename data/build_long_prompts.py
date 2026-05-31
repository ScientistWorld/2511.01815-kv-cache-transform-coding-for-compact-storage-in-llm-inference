from __future__ import annotations

import argparse
import json
from pathlib import Path


TOPICS = [
    ("cache residency", "reuse distance", "prefix sharing", "decode handoff"),
    ("transform coding", "principal components", "adaptive precision", "entropy stream"),
    ("retrieval note", "document identifier", "slot value", "verification token"),
    ("serving queue", "prefill worker", "warm storage", "request routing"),
    ("calibration batch", "feature covariance", "token sample", "basis refresh"),
    ("quality check", "logit drift", "top token", "restored cache"),
]


def _paragraph(topic: tuple[str, str, str, str], repeat: int) -> str:
    a, b, c, d = topic
    sentences = []
    for index in range(repeat):
        sentences.append(
            f"Record {index:03d} describes {a}: the {b} is tracked with a stable "
            f"{c}, and the {d} must remain consistent after the stored state is restored."
        )
        sentences.append(
            f"The operator compares exact cache reuse with compressed reuse for {a}, "
            f"checking whether the next response changes when the same prefix is replayed."
        )
    return " ".join(sentences)


def build_prompts() -> dict[str, list[str]]:
    calibration = []
    evaluation = []
    for index, topic in enumerate(TOPICS):
        body = _paragraph(topic, repeat=34)
        calibration.append(
            f"Calibration document {index}. This synthetic service trace contains repeated "
            f"but not identical cache-management facts. {body}"
        )
        evaluation.append(
            f"Evaluation document {index}. A language model server stores a reusable prefix "
            f"for a later turn. {body} The final comparison asks whether the compressed "
            f"cache preserves the next token distribution for"
        )
    return {"calibration": calibration, "evaluation": evaluation[:4]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/kvtc_long_prompts.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(build_prompts(), handle, indent=2)


if __name__ == "__main__":
    main()
