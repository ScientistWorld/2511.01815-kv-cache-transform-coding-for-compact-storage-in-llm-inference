"""Build natural-text prompts (GSM8K few-shot style) for the substitute-data check.

Diagnostic only, not a gym input.  Each document concatenates GSM8K test
question/answer pairs until it exceeds ~3000 characters (> 512 tokens), so the
512-token truncation used by the gym lands inside natural text.  Calibration
and evaluation documents use disjoint GSM8K items.
"""
import json
import sys
from pathlib import Path

src = Path(sys.argv[1])
out = Path(sys.argv[2])
items = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]


def docs(start, count, header):
    result, i = [], start
    for d in range(count):
        parts = [f"{header} {d}. Solve the following grade-school math problems step by step.\n\n"]
        while sum(len(p) for p in parts) < 3000:
            it = items[i]
            i += 1
            parts.append(f"Question: {it['question']}\nAnswer: {it['answer']}\n\n")
        result.append("".join(parts))
    return result, i


calibration, nxt = docs(0, 6, "Worksheet")
evaluation, _ = docs(nxt + 50, 6, "Worksheet")
out.write_text(json.dumps({"calibration": calibration, "evaluation": evaluation}, indent=2))
print(len(calibration), len(evaluation), [len(x) for x in evaluation])
