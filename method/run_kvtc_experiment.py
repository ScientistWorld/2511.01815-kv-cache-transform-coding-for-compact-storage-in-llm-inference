from __future__ import annotations

import argparse
import json
import numbers
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from method.kvtc import (
    apply_rotary_to_flat_cache,
    calibrate,
    compress_flat_cache,
    flatten_cache,
    rotary_spec_from_config,
    unflatten_cache,
)


def _load_prompts(path: Path) -> dict[str, list[str]]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _tokenize(tokenizer, text: str, max_tokens: int, device: torch.device) -> torch.Tensor:
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_tokens)
    return encoded.input_ids.to(device)


@torch.inference_mode()
def _collect_cache_matrices(model, tokenizer, prompts: list[str], args, device: torch.device):
    key_mats = []
    value_mats = []
    rotary_spec = rotary_spec_from_config(model.config)
    for index, text in enumerate(prompts, start=1):
        print(f"[kvtc] collecting calibration cache {index}/{len(prompts)}", flush=True)
        ids = _tokenize(tokenizer, text, args.max_tokens, device)
        if ids.shape[1] < args.sink_tokens + 4:
            continue
        outputs = model(input_ids=ids, use_cache=True)
        key_flat, key_meta = flatten_cache(
            outputs.past_key_values,
            "key",
            args.sink_tokens,
            min(args.window_tokens, ids.shape[1] // 4),
            rotary_spec=rotary_spec,
            undo_rope=True,
        )
        value_flat, value_meta = flatten_cache(outputs.past_key_values, "value", args.sink_tokens, min(args.window_tokens, ids.shape[1] // 4))
        key_mats.append(key_flat[key_meta["compress_start"] : key_meta["compress_end"]])
        value_mats.append(value_flat[value_meta["compress_start"] : value_meta["compress_end"]])
    if not key_mats:
        raise RuntimeError("No calibration matrices were collected; prompts are too short.")
    return key_mats, value_mats


def _sse_pair(original: torch.Tensor, restored: torch.Tensor) -> tuple[float, float]:
    diff = original - restored
    return float((diff * diff).sum().item()), float((original * original).sum().clamp_min(1e-12).item())


def _patch_cache_template(template_cache, restored_past):
    for layer_index, (key_tensor, value_tensor) in enumerate(restored_past):
        if hasattr(template_cache, "key_cache") and hasattr(template_cache, "value_cache"):
            template_cache.key_cache[layer_index] = key_tensor
            template_cache.value_cache[layer_index] = value_tensor
            continue
        if hasattr(template_cache, "layers"):
            layer = template_cache.layers[layer_index]
            for key_attr, value_attr in (
                ("keys", "values"),
                ("key_cache", "value_cache"),
                ("key_states", "value_states"),
            ):
                if hasattr(layer, key_attr) and hasattr(layer, value_attr):
                    setattr(layer, key_attr, key_tensor)
                    setattr(layer, value_attr, value_tensor)
                    break
    return template_cache


def _as_transformers_cache(restored_past, template_cache=None):
    """Return a cache object for modern Transformers while keeping legacy support."""
    if hasattr(restored_past, "get_seq_length"):
        return restored_past
    try:
        from transformers.cache_utils import DynamicCache
    except ImportError:
        DynamicCache = None
    if DynamicCache is not None:
        if hasattr(DynamicCache, "from_legacy_cache"):
            converted = DynamicCache.from_legacy_cache(restored_past)
            if hasattr(converted, "get_seq_length"):
                return converted
        try:
            converted = DynamicCache()
            for layer_index, (key_tensor, value_tensor) in enumerate(restored_past):
                converted.update(key_tensor, value_tensor, layer_index)
            if hasattr(converted, "get_seq_length"):
                return converted
        except Exception:
            pass
    if template_cache is not None:
        patched = _patch_cache_template(template_cache, restored_past)
        if hasattr(patched, "get_seq_length"):
            return patched
    return restored_past


@torch.inference_mode()
def _evaluate_prompt(model, tokenizer, text: str, key_cal, value_cal, args, device: torch.device):
    ids = _tokenize(tokenizer, text, args.max_tokens, device)
    if ids.shape[1] < args.sink_tokens + 6:
        raise RuntimeError("Evaluation prompt is too short.")
    rotary_spec = rotary_spec_from_config(model.config)
    prefix = ids[:, :-1]
    probe = ids[:, -1:]
    prefix_outputs = model(input_ids=prefix, use_cache=True)
    key_flat, key_meta = flatten_cache(
        prefix_outputs.past_key_values,
        "key",
        args.sink_tokens,
        min(args.window_tokens, prefix.shape[1] // 4),
        rotary_spec=rotary_spec,
        undo_rope=True,
    )
    value_flat, value_meta = flatten_cache(prefix_outputs.past_key_values, "value", args.sink_tokens, min(args.window_tokens, prefix.shape[1] // 4))
    key_encoded, key_restored = compress_flat_cache(key_flat, key_meta, key_cal)
    value_encoded, value_restored = compress_flat_cache(value_flat, value_meta, value_cal)
    if rotary_spec is not None:
        key_restored_for_model = apply_rotary_to_flat_cache(key_restored, key_meta, rotary_spec, inverse=False)
    else:
        key_restored_for_model = key_restored
    restored_legacy = unflatten_cache(
        key_restored_for_model,
        value_restored,
        key_meta,
        value_meta,
        device=device,
        dtype=next(model.parameters()).dtype,
    )

    original_next = model(input_ids=probe, past_key_values=prefix_outputs.past_key_values, use_cache=True).logits[:, -1, :]
    restored_past = _as_transformers_cache(restored_legacy)
    if not hasattr(restored_past, "get_seq_length") and hasattr(prefix_outputs.past_key_values, "get_seq_length"):
        template_outputs = model(input_ids=prefix, use_cache=True)
        restored_past = _as_transformers_cache(restored_legacy, template_outputs.past_key_values)
    compressed_next = model(input_ids=probe, past_key_values=restored_past, use_cache=True).logits[:, -1, :]

    original_log_probs = F.log_softmax(original_next.float(), dim=-1)
    compressed_log_probs = F.log_softmax(compressed_next.float(), dim=-1)
    kl = F.kl_div(compressed_log_probs, original_log_probs.exp(), reduction="batchmean")
    top1_same = torch.argmax(original_next, dim=-1).eq(torch.argmax(compressed_next, dim=-1)).float().mean()
    key_original = key_flat[key_meta["compress_start"] : key_meta["compress_end"]]
    key_reconstructed = key_restored[key_meta["compress_start"] : key_meta["compress_end"]]
    value_original = value_flat[value_meta["compress_start"] : value_meta["compress_end"]]
    value_reconstructed = value_restored[value_meta["compress_start"] : value_meta["compress_end"]]
    key_error_sse, key_original_sse = _sse_pair(key_original, key_reconstructed)
    value_error_sse, value_original_sse = _sse_pair(value_original, value_reconstructed)
    original_bytes = 0
    compressed_bytes = 0
    if key_encoded is not None:
        original_bytes += key_encoded.uncompressed_bytes_16bit
        compressed_bytes += key_encoded.compressed_bytes
    if value_encoded is not None:
        original_bytes += value_encoded.uncompressed_bytes_16bit
        compressed_bytes += value_encoded.compressed_bytes
    compression_ratio = original_bytes / max(1, compressed_bytes)
    return {
        "compression_ratio": compression_ratio,
        "next_token_kl": float(kl.item()),
        "top1_agreement_percent": float(top1_same.item() * 100.0),
        "key_relative_mse": key_error_sse / max(key_original_sse, 1e-12),
        "value_relative_mse": value_error_sse / max(value_original_sse, 1e-12),
        "compressed_bytes": compressed_bytes,
        "original_bytes_16bit": original_bytes,
        "original_logits": original_next.float().cpu().squeeze(0).tolist(),
        "compressed_logits": compressed_next.float().cpu().squeeze(0).tolist(),
        "key_error_sse": key_error_sse,
        "key_original_sse": key_original_sse,
        "value_error_sse": value_error_sse,
        "value_original_sse": value_original_sse,
    }


def _mean_dict(rows: list[dict[str, object]]) -> dict[str, float]:
    keys = rows[0].keys()
    return {
        key: float(sum(float(row[key]) for row in rows) / len(rows))
        for key in keys
        if all(isinstance(row.get(key), numbers.Real) for row in rows)
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--prompts", type=Path, default=Path("data/prompts.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/kvtc_smoke"))
    parser.add_argument("--method-name", default=None)
    parser.add_argument("--target-compression", type=float, default=16.0)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--sink-tokens", type=int, default=4)
    parser.add_argument("--window-tokens", type=int, default=16)
    args = parser.parse_args()

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"[kvtc] loading tokenizer and model from {args.model} on {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, local_files_only=True).to(device)
    model.eval()

    prompts = _load_prompts(args.prompts)
    key_mats, value_mats = _collect_cache_matrices(model, tokenizer, prompts["calibration"], args, device)
    print(f"[kvtc] calibrating key transform with {len(key_mats)} matrices", flush=True)
    key_cal = calibrate(key_mats, rank=args.rank, target_compression=args.target_compression)
    print(f"[kvtc] calibrating value transform with {len(value_mats)} matrices", flush=True)
    value_cal = calibrate(value_mats, rank=args.rank, target_compression=args.target_compression)

    rows = []
    for index, text in enumerate(prompts["evaluation"], start=1):
        print(f"[kvtc] evaluating compressed cache {index}/{len(prompts['evaluation'])}", flush=True)
        rows.append(_evaluate_prompt(model, tokenizer, text, key_cal, value_cal, args, device))
    metrics = _mean_dict(rows)
    metrics.update(
        {
            "num_eval_prompts": len(rows),
            "target_compression": args.target_compression,
            "rank": args.rank,
            "sink_tokens": args.sink_tokens,
            "window_tokens": args.window_tokens,
            "model": args.model,
        }
    )
    method_name = args.method_name
    if method_name is None:
        compression_label = int(args.target_compression) if args.target_compression.is_integer() else args.target_compression
        method_name = f"kvtc{compression_label}x"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump({method_name: metrics, "per_prompt": rows}, handle, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
