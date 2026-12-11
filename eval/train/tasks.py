"""Visible train-slice contexts (same construction as the hidden test, different data and seed).

Each context is a token sequence whose KV cache is stored and restored; one or
more queries are then appended and the answer tokens are scored.

  retrieval  JSON object of random UUID key/value pairs; the queried pairs sit in
             the stored (compressed) region; 4 queries per context.
             (Lost-in-the-Middle key-value retrieval, as in the paper.)
  gsm8k      8-shot chain-of-thought prompt; scored on the reference solution
             of a held-out question.  (GSM8K 8-shot CoT, as in the paper.)
  text       first 1536 tokens of a web or math-reasoning document; scored on
             the next 64 tokens.  (Held-out perplexity, as in the paper.)
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

SINK_TOKENS = 4
WINDOW_TOKENS = 128
SEED = 20251101
COUNTS = {"retrieval": 16, "gsm8k": 16, "text": 16}
MATERIAL = Path(__file__).resolve().parents[2] / "data" / "corpora" / "eval_train.json"

RETRIEVAL_TARGET_TOKENS = 1700
RETRIEVAL_QUERIES = 4
GSM8K_SHOTS = 8
GSM8K_ANSWER_TOKENS = 128
TEXT_CONTEXT_TOKENS = 1536
TEXT_ANSWER_TOKENS = 64


@dataclass
class Query:
    new_ids: list[int]          # tokens fed after the stored cache
    ans_start: int              # logits[ans_start + j] predicts answer token j
    answer_ids: list[int]


@dataclass
class Context:
    task: str
    cached_ids: list[int]       # tokens whose cache is stored
    queries: list[Query] = field(default_factory=list)

    @property
    def region(self) -> tuple[int, int]:
        return SINK_TOKENS, len(self.cached_ids) - WINDOW_TOKENS


def _split(ctx_ids: list[int], query_ids: list[int], answer_ids: list[int]) -> tuple[list[int], Query]:
    cached = ctx_ids[:-1]
    new = [ctx_ids[-1]] + query_ids + answer_ids[:-1]
    return cached, Query(new_ids=new, ans_start=len(query_ids), answer_ids=list(answer_ids))


def _uuid(rng: random.Random) -> str:
    # UUID-shaped random hex string whose first character is a decimal digit, so
    # the value tokenizes the same inside the JSON (after a quote) and alone in
    # the answer (a leading letter would merge with the quote in the context).
    h = f"{rng.randrange(10)}{rng.getrandbits(124):031x}"
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


def _retrieval(tok, rng: random.Random) -> Context:
    head = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
            "Extract the value corresponding to the specified key in the JSON object below.\n\nJSON data:\n{")
    pairs: list[tuple[str, str]] = []
    while True:
        pairs.append((_uuid(rng), _uuid(rng)))
        body = ", ".join(f'"{k}": "{v}"' for k, v in pairs)
        if len(tok(head + body + "}").input_ids) >= RETRIEVAL_TARGET_TOKENS:
            break
    text = head + ", ".join(f'"{k}": "{v}"' for k, v in pairs) + "}"
    enc = tok(text, return_offsets_mapping=True)
    ids, offsets = enc.input_ids, enc.offset_mapping
    cached_len = len(ids) - 1
    lo, hi = SINK_TOKENS, cached_len - WINDOW_TOKENS
    eligible = []
    cursor = len(head)
    for k, v in pairs:
        item = f'"{k}": "{v}"'
        a = text.index(item, cursor)
        b = a + len(item)
        cursor = b
        toks = [i for i, (s, e) in enumerate(offsets) if e > a and s < b]
        if toks and toks[0] >= lo and toks[-1] < hi:
            eligible.append((k, v))
    chosen = rng.sample(eligible, RETRIEVAL_QUERIES)
    ctx = Context(task="retrieval", cached_ids=[])
    for k, v in chosen:
        # the reply is opened with a quote so the scored tokens are the value itself
        # (without it the first token mostly measures the model's answer format)
        q = tok(f'\n\nKey: "{k}"\nCorresponding value:<|im_end|>\n<|im_start|>assistant\n"').input_ids
        a = tok(v).input_ids
        cached, query = _split(ids, q, a)
        ctx.cached_ids = cached
        ctx.queries.append(query)
    return ctx


def _clean_gsm8k(answer: str) -> str:
    body, _, final = answer.partition("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f"{body}\nThe answer is {final.strip()}."


def _gsm8k(tok, items: list[dict], target: int, rng: random.Random) -> Context:
    others = [i for i in range(len(items)) if i != target]
    shots = rng.sample(others, GSM8K_SHOTS)
    prompt = "".join(f"Question: {items[i]['question']}\nAnswer: {_clean_gsm8k(items[i]['answer'])}\n\n" for i in shots)
    ids = tok(prompt).input_ids
    q = tok(f"Question: {items[target]['question']}\nAnswer:").input_ids
    a = tok(" " + _clean_gsm8k(items[target]["answer"])).input_ids[:GSM8K_ANSWER_TOKENS]
    cached, query = _split(ids, q, a)
    return Context(task="gsm8k", cached_ids=cached, queries=[query])


def _text(tok, doc: dict) -> Context | None:
    ids = tok(doc["text"]).input_ids
    if len(ids) < TEXT_CONTEXT_TOKENS + TEXT_ANSWER_TOKENS:
        return None
    cached, query = _split(ids[:TEXT_CONTEXT_TOKENS], [], ids[TEXT_CONTEXT_TOKENS:TEXT_CONTEXT_TOKENS + TEXT_ANSWER_TOKENS])
    return Context(task="text", cached_ids=cached, queries=[query])


def build_contexts(tok) -> list[Context]:
    material = json.loads(MATERIAL.read_text(encoding="utf-8"))
    rng = random.Random(SEED)
    contexts: list[Context] = []
    for _ in range(COUNTS["retrieval"]):
        contexts.append(_retrieval(tok, rng))
    items = material["gsm8k"]
    targets = rng.sample(range(len(items)), COUNTS["gsm8k"])
    for t in targets:
        contexts.append(_gsm8k(tok, items, t, rng))
    docs = material["text_documents"]
    text_ctx = [c for c in (_text(tok, d) for d in docs) if c is not None]
    contexts.extend(text_ctx[: COUNTS["text"]])
    for c in contexts:
        lo, hi = c.region
        if hi - lo < 256:
            raise RuntimeError(f"{c.task} context too short ({len(c.cached_ids)} tokens)")
    return contexts
