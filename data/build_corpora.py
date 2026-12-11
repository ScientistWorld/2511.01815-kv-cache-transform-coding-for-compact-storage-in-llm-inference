"""Fetch the public text used by this environment and write data/corpora/*.json.

Sources (all public, fetched through the Hugging Face datasets-server rows API):
  * HuggingFaceFW/fineweb (sample-10BT)   generic web text, language_score >= 0.95
  * open-r1/OpenR1-Math-220k (default)    math reasoning traces (~94K rows)
  * openai/gsm8k (main, train split)      grade-school math word problems

Outputs
  data/corpora/calibration.json   ~320K tokens of documents (50/50 FineWeb/OpenR1)
                                  that methods may use to fit codec parameters.
  data/corpora/eval_train.json    material for the visible (train) evaluation slice.

Row ranges are disjoint from each other and from the rows the hidden test uses.
The script is idempotent: existing output files are left untouched unless
--force is given.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://datasets-server.huggingface.co/rows"


def fetch_rows(dataset: str, config: str, split: str, offset: int, length: int = 100) -> list[dict]:
    query = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    )
    for attempt in range(6):
        try:
            with urllib.request.urlopen(f"{API}?{query}", timeout=120) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            return [item["row"] for item in payload.get("rows", [])]
        except Exception as exc:  # network hiccup / rate limit
            wait = 5 * (attempt + 1)
            print(f"  fetch failed ({exc}); retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"could not fetch {dataset} offset {offset}")


def fineweb_docs(start: int, min_tokens: int, max_docs: int, token_budget: int | None = None) -> list[dict]:
    docs: list[dict] = []
    total = 0
    offset = start
    while len(docs) < max_docs and (token_budget is None or total < token_budget):
        rows = fetch_rows("HuggingFaceFW/fineweb", "sample-10BT", "train", offset)
        if not rows:
            break
        for row in rows:
            try:
                score = float(row.get("language_score", 0.0))
                ntok = int(row.get("token_count", 0))
            except (TypeError, ValueError):
                continue
            if score < 0.95 or ntok < min_tokens:
                continue
            docs.append({"source": "fineweb", "id": row.get("id"), "row": offset, "text": row["text"]})
            total += min(ntok, 4096)
            if len(docs) >= max_docs or (token_budget is not None and total >= token_budget):
                break
        offset += len(rows)
        time.sleep(0.3)
    return docs


def _first_generation(row: dict) -> str | None:
    gens = row.get("generations")
    if isinstance(gens, str):
        try:
            gens = json.loads(gens)
        except json.JSONDecodeError:
            return None
    if not isinstance(gens, list) or not gens:
        return None
    text = gens[0]
    return text if isinstance(text, str) else None


def openr1_docs(start: int, min_chars: int, max_docs: int, token_budget: int | None = None) -> list[dict]:
    docs: list[dict] = []
    total = 0
    offset = start
    while len(docs) < max_docs and (token_budget is None or total < token_budget):
        rows = fetch_rows("open-r1/OpenR1-Math-220k", "default", "train", offset)
        if not rows:
            break
        for row in rows:
            trace = _first_generation(row)
            if trace is None or len(trace) < min_chars:
                continue
            text = f"{row.get('problem', '').strip()}\n\n{trace}"
            docs.append({"source": "openr1math", "id": row.get("uuid"), "row": offset, "text": text})
            total += min(len(text) // 4, 4096)  # rough token estimate (~4 chars/token)
            if len(docs) >= max_docs or (token_budget is not None and total >= token_budget):
                break
        offset += len(rows)
        time.sleep(0.3)
    return docs


def gsm8k_items(split: str, start: int, count: int) -> list[dict]:
    items: list[dict] = []
    offset = start
    while len(items) < count:
        rows = fetch_rows("openai/gsm8k", "main", split, offset)
        if not rows:
            break
        for row in rows:
            items.append({"question": row["question"], "answer": row["answer"], "row": offset})
            offset += 1
            if len(items) >= count:
                break
        time.sleep(0.3)
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "corpora")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    calib_path = args.out_dir / "calibration.json"
    if args.force or not calib_path.exists():
        print("[corpora] fetching calibration documents (FineWeb + OpenR1-Math)", flush=True)
        fw = fineweb_docs(start=0, min_tokens=1100, max_docs=400, token_budget=165_000)
        r1 = openr1_docs(start=0, min_chars=4400, max_docs=400, token_budget=165_000)
        calib_path.write_text(json.dumps({"documents": fw + r1}, indent=1), encoding="utf-8")
        print(f"[corpora] wrote {calib_path} ({len(fw)} fineweb + {len(r1)} openr1 docs)", flush=True)

    train_path = args.out_dir / "eval_train.json"
    if args.force or not train_path.exists():
        print("[corpora] fetching visible evaluation material", flush=True)
        fw = fineweb_docs(start=200_000, min_tokens=1750, max_docs=4)
        r1 = openr1_docs(start=40_000, min_chars=7600, max_docs=4)
        gsm = gsm8k_items("train", start=0, count=120)
        train_path.write_text(
            json.dumps({"text_documents": fw + r1, "gsm8k": gsm}, indent=1), encoding="utf-8"
        )
        print(f"[corpora] wrote {train_path}", flush=True)


if __name__ == "__main__":
    main()
