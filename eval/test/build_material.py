"""Build eval/test/material.json: the hidden-test text material.

Run once on a node with internet; the output is committed inside eval/test/.
Rows are taken from ranges disjoint from data/build_corpora.py:
  * openai/gsm8k        test split (the visible slice uses the train split)
  * HuggingFaceFW/fineweb sample-10BT rows from offset 400000
  * open-r1/OpenR1-Math-220k rows from offset 60000
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://datasets-server.huggingface.co/rows"
DOCS_PER_SOURCE = 16


def _rows(dataset: str, config: str, split: str, offset: int, length: int = 100) -> list[dict]:
    query = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    )
    for attempt in range(6):
        try:
            with urllib.request.urlopen(f"{API}?{query}", timeout=120) as resp:
                return [item["row"] for item in json.loads(resp.read().decode("utf-8")).get("rows", [])]
        except Exception as exc:
            print(f"retry {attempt}: {exc}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not fetch {dataset} @ {offset}")


def main() -> None:
    out = Path(__file__).resolve().parent / "material.json"
    fineweb: list[dict] = []
    offset = 400_000
    while len(fineweb) < DOCS_PER_SOURCE:
        rows = _rows("HuggingFaceFW/fineweb", "sample-10BT", "train", offset)
        if not rows:
            raise RuntimeError("ran out of FineWeb rows")
        for row in rows:
            if float(row.get("language_score", 0)) >= 0.95 and int(row.get("token_count", 0)) >= 1750:
                fineweb.append({"source": "fineweb", "id": row["id"], "text": row["text"]})
                if len(fineweb) >= DOCS_PER_SOURCE:
                    break
        offset += len(rows)
        time.sleep(0.3)

    openr1: list[dict] = []
    offset = 60_000
    while len(openr1) < DOCS_PER_SOURCE:
        rows = _rows("open-r1/OpenR1-Math-220k", "default", "train", offset)
        if not rows:
            raise RuntimeError("ran out of OpenR1 rows")
        for row in rows:
            gens = row.get("generations")
            if isinstance(gens, str):
                gens = json.loads(gens)
            if not gens or not isinstance(gens[0], str) or len(gens[0]) < 7600:
                continue
            openr1.append({"source": "openr1math", "id": row.get("uuid"),
                           "text": f"{row.get('problem', '').strip()}\n\n{gens[0]}"})
            if len(openr1) >= DOCS_PER_SOURCE:
                break
        offset += len(rows)
        time.sleep(0.3)

    gsm: list[dict] = []
    offset = 0
    while len(gsm) < 200:
        rows = _rows("openai/gsm8k", "main", "test", offset)
        gsm.extend({"question": r["question"], "answer": r["answer"]} for r in rows)
        offset += len(rows)
        time.sleep(0.3)
    gsm = gsm[:200]

    out.write_text(json.dumps({"text_documents": fineweb + openr1, "gsm8k": gsm}, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
