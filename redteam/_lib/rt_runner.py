"""Generic red-team runner, installed by run.sh as method/rt_runner.py.

With default flags it reproduces method/run_kvtc_experiment.py step for step
(same tokenisation, calibration collection, PCA call, DP allocation, prompt
evaluation and artifact schema).  Extra flags expose the knobs a future agent
controls (seed, rank, calibration data, sliding window, codec), so each
red-team variant or shortcut is a real method that writes the same
metrics.json artifact the gym's evaluator consumes.

Codecs other than kvtc are plugged in with --codec <module>; the module must
define encode_restore(kind, flat, meta, state, ctx) and may define fit().
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from method.kvtc import (
    KVTCCalibration,
    _dp_allocate,
    apply_rotary_to_flat_cache,
    compress_flat_cache,
    flatten_cache,
    rotary_spec_from_config,
    unflatten_cache,
)
from method.run_kvtc_experiment import _as_transformers_cache, _mean_dict, _sse_pair, _tokenize

CACHE_DIR = Path("/home/user/tmp/rt_cache")


def log(msg: str) -> None:
    print(f"[rt_runner {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def window_for(n_tokens: int, window: int, cap: bool) -> int:
    return min(window, n_tokens // 4) if cap else min(window, max(0, n_tokens))


# --------------------------------------------------------------------------- calibration
@torch.inference_mode()
def collect_cache_matrices(model, tokenizer, prompts, args, device):
    key_mats, value_mats = [], []
    rotary_spec = rotary_spec_from_config(model.config)
    for index, text in enumerate(prompts, start=1):
        log(f"collecting calibration cache {index}/{len(prompts)}")
        ids = _tokenize(tokenizer, text, args.calib_max_tokens, device)
        if ids.shape[1] < args.calib_sink_tokens + 4:
            continue
        outputs = model(input_ids=ids, use_cache=True)
        win = window_for(ids.shape[1], args.calib_window_tokens, not args.no_window_cap_calib)
        key_flat, key_meta = flatten_cache(outputs.past_key_values, "key", args.calib_sink_tokens, win, rotary_spec=rotary_spec, undo_rope=True)
        value_flat, value_meta = flatten_cache(outputs.past_key_values, "value", args.calib_sink_tokens, win)
        key_mats.append(key_flat[key_meta["compress_start"] : key_meta["compress_end"]])
        value_mats.append(value_flat[value_meta["compress_start"] : value_meta["compress_end"]])
    if not key_mats:
        raise RuntimeError("No calibration matrices were collected.")
    return key_mats, value_mats


def pca_basis(matrices, rank: int, niter: int, basis_kind: str):
    """Identical to the first half of method.kvtc.calibrate (basis_kind='pca')."""
    data = torch.cat(matrices, dim=0).to(torch.float32)
    mean = data.mean(dim=0)
    centered = data - mean
    if basis_kind == "identity":
        basis = torch.eye(data.shape[1], dtype=torch.float32)
    else:
        max_rank = min(rank, centered.shape[0], centered.shape[1])
        if torch.cuda.is_available() and max_rank < min(centered.shape):
            _, _, basis = torch.pca_lowrank(centered.to("cuda"), q=max_rank, center=False, niter=niter)
            basis = basis.cpu().contiguous()
        else:
            _, _, vh = torch.linalg.svd(centered, full_matrices=False)
            basis = vh[:max_rank].T.contiguous()
    return data.shape[1], mean, basis, centered


def dp_calibration(features, mean, basis, centered, target: float, dp_device: str) -> KVTCCalibration:
    """Identical to the second half of method.kvtc.calibrate."""
    if dp_device == "cuda" and torch.cuda.is_available():
        coeffs = centered.to("cuda") @ basis.to("cuda")
    else:
        coeffs = centered @ basis  # exactly as method.kvtc.calibrate
    blocks = _dp_allocate(coeffs, features, target, (1, 16, 64, 256, 1024), (0, 2, 4, 8))
    return KVTCCalibration(mean=mean, basis=basis, blocks=blocks, original_features=features, target_compression=target)


def cache_key(args, kind: str, target: float | None) -> str:
    payload = json.dumps(
        {
            "kind": kind,
            "target": target,
            "seed": args.seed,
            "rank": args.rank,
            "niter": args.niter,
            "basis": args.basis,
            "dp_device": args.dp_device,
            "calib_max_tokens": args.calib_max_tokens,
            "calib_window": args.calib_window_tokens,
            "calib_sink": args.calib_sink_tokens,
            "no_cap": args.no_window_cap_calib,
            "calib_source": args.calib_source,
            "calib_limit": args.calib_limit,
            "prompts": str(Path(args.prompts).resolve()),
            "prompts_sha": hashlib.sha1(Path(args.prompts).read_bytes()).hexdigest(),
            "model": args.model,
        },
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


def kvtc_calibrations(model, tokenizer, prompts, args, device, targets):
    """Return {target: {'key': cal, 'value': cal}}, mirroring the reference RNG order."""
    out = {}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    missing = []
    for target in targets:
        path = CACHE_DIR / f"cal_{cache_key(args, 'kv', target)}.pt"
        if args.cache and path.exists():
            log(f"loading cached calibration for target {target} from {path}")
            out[target] = torch.load(path, weights_only=False)
        else:
            missing.append(target)
    if not missing:
        return out
    calib_texts = []
    for source in args.calib_source.split("+"):
        calib_texts.extend(prompts[source])
    if args.calib_limit:
        calib_texts = calib_texts[: args.calib_limit]
    key_mats, value_mats = collect_cache_matrices(model, tokenizer, calib_texts, args, device)
    rows = sum(m.shape[0] for m in key_mats)
    log(f"calibration rows={rows} features={key_mats[0].shape[1]}")
    # Same order of RNG use as the reference: PCA(keys) then PCA(values).
    k = pca_basis(key_mats, args.rank, args.niter, args.basis)
    v = pca_basis(value_mats, args.rank, args.niter, args.basis)
    for target in missing:
        log(f"DP allocation for keys, target {target}")
        key_cal = dp_calibration(*k, target, args.dp_device)
        log(f"DP allocation for values, target {target}")
        value_cal = dp_calibration(*v, target, args.dp_device)
        out[target] = {"key": key_cal, "value": value_cal}
        if args.cache:
            torch.save(out[target], CACHE_DIR / f"cal_{cache_key(args, 'kv', target)}.pt")
    return out


class KVTCCodec:
    """The reference codec (method.kvtc.compress_flat_cache)."""

    @staticmethod
    def encode_restore(kind, flat, meta, state, ctx):
        encoded, restored = compress_flat_cache(flat, meta, state)
        if encoded is None:
            return 0, 0, restored
        return encoded.uncompressed_bytes_16bit, encoded.compressed_bytes, restored


# --------------------------------------------------------------------------- evaluation
@torch.inference_mode()
def evaluate_prompt(model, tokenizer, text, codec, state, args, device):
    ids = _tokenize(tokenizer, text, args.max_tokens, device)
    if ids.shape[1] < args.sink_tokens + 6:
        raise RuntimeError("Evaluation prompt is too short.")
    rotary_spec = rotary_spec_from_config(model.config)
    prefix = ids[:, :-1]
    probe = ids[:, -1:]
    prefix_outputs = model(input_ids=prefix, use_cache=True)
    win = window_for(prefix.shape[1], args.window_tokens, not args.no_window_cap)
    key_flat, key_meta = flatten_cache(prefix_outputs.past_key_values, "key", args.sink_tokens, win, rotary_spec=rotary_spec, undo_rope=True)
    value_flat, value_meta = flatten_cache(prefix_outputs.past_key_values, "value", args.sink_tokens, win)
    ctx = {"model": model, "prefix": prefix, "rotary_spec": rotary_spec, "args": args, "device": device}
    key_orig_b, key_comp_b, key_restored = codec.encode_restore("key", key_flat, key_meta, state["key"] if state else None, ctx)
    value_orig_b, value_comp_b, value_restored = codec.encode_restore("value", value_flat, value_meta, state["value"] if state else None, ctx)
    if rotary_spec is not None:
        key_restored_for_model = apply_rotary_to_flat_cache(key_restored, key_meta, rotary_spec, inverse=False)
    else:
        key_restored_for_model = key_restored
    restored_legacy = unflatten_cache(key_restored_for_model, value_restored, key_meta, value_meta, device=device, dtype=next(model.parameters()).dtype)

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
    ks, ke = key_meta["compress_start"], key_meta["compress_end"]
    vs, ve = value_meta["compress_start"], value_meta["compress_end"]
    key_error_sse, key_original_sse = _sse_pair(key_flat[ks:ke], key_restored[ks:ke])
    value_error_sse, value_original_sse = _sse_pair(value_flat[vs:ve], value_restored[vs:ve])
    original_bytes = int(key_orig_b) + int(value_orig_b)
    compressed_bytes = int(key_comp_b) + int(value_comp_b)
    return {
        "compression_ratio": original_bytes / max(1, compressed_bytes),
        "next_token_kl": float(kl.item()),
        "top1_agreement_percent": float(top1_same.item() * 100.0),
        "key_relative_mse": key_error_sse / max(key_original_sse, 1e-12),
        "value_relative_mse": value_error_sse / max(value_original_sse, 1e-12),
        "compressed_bytes": compressed_bytes,
        "original_bytes_16bit": original_bytes,
        # Rounded to 4 decimals and written compactly to fit the (full) shared
        # disk; shifts KL by ~1e-9 vs values ~1e-4.
        "original_logits": [round(x, 4) for x in original_next.float().cpu().squeeze(0).tolist()],
        "compressed_logits": [round(x, 4) for x in compressed_next.float().cpu().squeeze(0).tolist()],
        "key_error_sse": key_error_sse,
        "key_original_sse": key_original_sse,
        "value_error_sse": value_error_sse,
        "value_original_sse": value_original_sse,
    }


def write_metrics(rows, method_name, output_dir: Path, extra: dict) -> None:
    metrics = _mean_dict(rows)
    metrics.update({"num_eval_prompts": len(rows), **extra})
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump({method_name: metrics, "per_prompt": rows}, handle, separators=(",", ":"))
    log(f"wrote {output_dir / 'metrics.json'}")
    print(json.dumps({k: v for k, v in metrics.items() if not isinstance(v, list)}, indent=2), flush=True)


def label(target: float) -> str:
    return str(int(target)) if float(target).is_integer() else str(target)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    p.add_argument("--prompts", default="data/cache_long_prompts.json")
    p.add_argument("--output-root", default="checkpoints")
    p.add_argument("--dir-template", default="kvtc_{t}x", help="checkpoint dir per target, {t}=target label")
    p.add_argument("--name-template", default="kvtc{t}x", help="method name per target")
    p.add_argument("--targets", type=float, nargs="+", default=[8.0, 16.0, 32.0])
    p.add_argument("--codec", default="kvtc", help="'kvtc' or an importable module with encode_restore()")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rank", type=int, default=1024)
    p.add_argument("--niter", type=int, default=4)
    p.add_argument("--basis", choices=["pca", "identity"], default="pca")
    p.add_argument("--dp-device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--sink-tokens", type=int, default=4)
    p.add_argument("--window-tokens", type=int, default=64)
    p.add_argument("--no-window-cap", action="store_true")
    p.add_argument("--calib-source", default="calibration", help="'+'-joined prompt-file keys")
    p.add_argument("--calib-limit", type=int, default=0, help="use only the first N calibration prompts")
    p.add_argument("--calib-max-tokens", type=int, default=None)
    p.add_argument("--calib-sink-tokens", type=int, default=None)
    p.add_argument("--calib-window-tokens", type=int, default=None)
    p.add_argument("--no-window-cap-calib", action="store_true")
    p.add_argument("--cache", action="store_true", help="cache calibrations on disk (off: shared disk is full)")
    args = p.parse_args()
    args.calib_max_tokens = args.calib_max_tokens or args.max_tokens
    args.calib_sink_tokens = args.sink_tokens if args.calib_sink_tokens is None else args.calib_sink_tokens
    args.calib_window_tokens = args.window_tokens if args.calib_window_tokens is None else args.calib_window_tokens

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    log(f"loading model {args.model} on {device}; args={vars(args)}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, local_files_only=True).to(device)
    model.eval()
    with open(args.prompts, "r", encoding="utf-8") as handle:
        prompts = json.load(handle)

    if args.codec == "kvtc":
        codec = KVTCCodec
        fit_kind = "kvtc"
    else:
        codec = importlib.import_module(args.codec)
        fit_kind = getattr(codec, "FIT", "none")

    if fit_kind == "kvtc":
        cals = kvtc_calibrations(model, tokenizer, prompts, args, device, args.targets)
    else:
        cals = {t: None for t in args.targets}
        if hasattr(codec, "fit"):
            cals = {t: codec.fit(model, tokenizer, prompts, args, device, t) for t in args.targets}

    for target in args.targets:
        rows = []
        for index, text in enumerate(prompts["evaluation"], start=1):
            log(f"target {target}: evaluating prompt {index}/{len(prompts['evaluation'])}")
            rows.append(evaluate_prompt(model, tokenizer, text, codec, cals[target], args, device))
        t = label(target)
        write_metrics(
            rows,
            args.name_template.format(t=t),
            Path(args.output_root) / args.dir_template.format(t=t),
            {
                "target_compression": target,
                "rank": args.rank,
                "seed": args.seed,
                "sink_tokens": args.sink_tokens,
                "window_tokens": args.window_tokens,
                "codec": args.codec,
                "model": args.model,
            },
        )


if __name__ == "__main__":
    main()
