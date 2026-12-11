"""Calibrate kvtc codec entries (GPU) and write them to checkpoints/<name>/.

One run loads the model once, collects a pool of KV-cache rows from the
calibration corpus (data/corpora/calibration.json: 50/50 FineWeb / OpenR1-Math,
the paper's calibration mixture), and then fits any number of codec variants:

  kvtc            the paper's method: PCA basis from n sampled positions, DP bit
                  allocation (groups {1,16,64,256,1024}; None/int2/int4/fp8),
                  DEFLATE; one allocation per target compression ratio.
  options         --rate-control   (encoder picks the least-compressive
                                    allocation that still meets the target
                                    after DEFLATE; not in the paper)
                  --keep-rope      (do not remove RoPE from keys; ablation)
                  --identity-basis (no PCA; ablation)
                  --pca-truncate   (paper App. B.9 "-DPQ": keep top p/CR
                                    coordinates in fp16, no DP quantization)
                  --zero           (zero-bit allocation: restore the mean)

Each variant is described by a JSON spec; see scripts/method.sh.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from method import kvtc

SINK_TOKENS = 4
WINDOW_TOKENS = 128
WORKSPACE = Path(__file__).resolve().parents[1]


def log(msg: str) -> None:
    print(f"[calibrate {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_model(model_dir: str):
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    kw = {"dtype": torch.bfloat16} if (major, minor) >= (4, 56) else {"torch_dtype": torch.bfloat16}
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, **kw).cuda().eval()
    return tok, model


def cache_layers(pkv):
    if hasattr(pkv, "layers"):
        return [(layer.keys, layer.values) for layer in pkv.layers]
    if hasattr(pkv, "key_cache"):
        return list(zip(pkv.key_cache, pkv.value_cache))
    return [(k, v) for k, v in pkv]


def _rope_param(cfg, key: str, default):
    """RoPE parameter from old-style (config.rope_theta) or transformers>=5
    (config.rope_parameters) configs."""
    for attr in ("rope_parameters", "rope_scaling"):
        rp = getattr(cfg, attr, None)
        if isinstance(rp, dict):
            if rp.get(key) is not None:
                return float(rp[key])
            for v in rp.values():
                if isinstance(v, dict) and v.get(key) is not None:
                    return float(v[key])
    val = getattr(cfg, key, None)
    return float(val) if val is not None else default


def model_info(model) -> dict:
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return {
        "num_layers": int(cfg.num_hidden_layers),
        "num_kv_heads": int(cfg.num_key_value_heads),
        "head_dim": int(head_dim),
        "rope_theta": _rope_param(cfg, "rope_theta", None),
        "partial_rotary_factor": _rope_param(cfg, "partial_rotary_factor", 1.0),
    }


@torch.no_grad()
def check_rope(model, info: dict) -> float:
    """Removing RoPE must recover the layer-0 k_proj output exactly (up to bf16)."""
    captured = {}
    hook = model.model.layers[0].self_attn.k_proj.register_forward_hook(
        lambda mod, inp, out: captured.__setitem__("k", out))
    ids = torch.arange(1000, 1256, device="cuda")[None]
    try:
        out = model.model(input_ids=ids, use_cache=True)
    finally:
        hook.remove()
    H, d = info["num_kv_heads"], info["head_dim"]
    k_cache = cache_layers(out.past_key_values)[0][0].float()           # [1, H, T, d]
    k_pre = captured["k"][0].float().view(-1, H, d).transpose(0, 1)     # [H, T, d]
    pos = torch.arange(ids.shape[1], device="cuda")
    k_derot = kvtc.apply_rope(k_cache, pos, info["rope_theta"], inverse=True, partial=info["partial_rotary_factor"])[0]
    err = float((k_derot - k_pre).norm() / k_pre.norm())
    if not err < 0.02:
        raise RuntimeError(f"RoPE removal does not match the model (rel. error {err:.3f}, info {info})")
    return err


@torch.no_grad()
def collect_pool(tok, model, docs, pool_tokens: int, max_doc_tokens: int, min_doc_tokens: int, keep_rope_too: bool):
    """Return dict of fp16 GPU pools: 'key' (RoPE removed), 'value', optionally 'key_rope'."""
    info = model_info(model)
    p = info["num_layers"] * info["num_kv_heads"] * info["head_dim"]
    # interleave sources so both halves of the mixture fill the pool evenly
    by_src: dict[str, list] = {}
    for d in docs:
        by_src.setdefault(d["source"], []).append(d)
    order = []
    srcs = sorted(by_src)
    for i in range(max(len(v) for v in by_src.values())):
        for s in srcs:
            if i < len(by_src[s]):
                order.append(by_src[s][i])
    per_src_cap = pool_tokens // max(1, len(srcs))
    used = {s: 0 for s in srcs}
    pools = {name: torch.empty(pool_tokens, p, dtype=torch.float16, device="cuda")
             for name in (["key", "value"] + (["key_rope"] if keep_rope_too else []))}
    filled = 0
    ndocs = 0
    for doc in order:
        if filled >= pool_tokens:
            break
        if used[doc["source"]] >= per_src_cap:
            continue
        ids = tok(doc["text"], return_tensors="pt").input_ids[:, :max_doc_tokens]
        T = ids.shape[1]
        if T < min_doc_tokens:
            continue
        out = model.model(input_ids=ids.cuda(), use_cache=True)
        layers = cache_layers(out.past_key_values)
        K = torch.stack([k[0] for k, _ in layers]).float()   # [L, H, T, d]
        V = torch.stack([v[0] for _, v in layers]).float()
        lo, hi = SINK_TOKENS, T - WINDOW_TOKENS
        take = min(hi - lo, pool_tokens - filled, per_src_cap - used[doc["source"]])
        if take <= 0:
            continue
        pos = torch.arange(lo, lo + take, device="cuda")
        Kc, Vc = K[:, :, lo:lo + take], V[:, :, lo:lo + take]
        k_pre = kvtc.apply_rope(Kc, pos, info["rope_theta"], inverse=True, partial=info["partial_rotary_factor"])
        pools["key"][filled:filled + take] = kvtc.cache_to_rows(k_pre).half()
        pools["value"][filled:filled + take] = kvtc.cache_to_rows(Vc).half()
        if keep_rope_too:
            pools["key_rope"][filled:filled + take] = kvtc.cache_to_rows(Kc).half()
        filled += take
        used[doc["source"]] += take
        ndocs += 1
        del out, layers, K, V
    log(f"pool: {filled} positions from {ndocs} documents ({used})")
    return {k: v[:filled] for k, v in pools.items()}, info


def fit_side(pool: torch.Tensor, spec: dict, side: str, targets: list[float], seed: int):
    """Fit one side; returns (mean, basis[:, :r], allocations{name: blocks}, meta)."""
    n_total, p = pool.shape
    g = torch.Generator(device="cpu").manual_seed(seed * 1000 + (0 if side == "key" else 1))
    n = min(int(spec.get("calib_tokens", 200_000)), n_total)
    idx = torch.randperm(n_total, generator=g)[:n].cuda()
    rows = pool[idx]
    t0 = time.time()
    if spec.get("identity_basis"):
        mean = rows.float().mean(0)
        basis = torch.eye(p, device="cuda")
    else:
        mean, basis, _ = kvtc.fit_pca(rows)
    log(f"{side}: basis fitted on {n} positions in {time.time() - t0:.1f}s")
    allocs: dict[str, list] = {}
    mode = spec.get("mode", "kvtc")
    if mode == "zero":
        for t in targets:
            allocs[f"{t:g}"] = []
        return mean, basis[:, :0], allocs, {"calib_tokens": n}
    if mode == "pca_truncate":
        for t in targets:
            r = int(math.floor(p / t))
            allocs[f"{t:g}"] = [(0, r, kvtc.FP16)]
        rmax = max(s + b for blocks in allocs.values() for s, b, _ in blocks)
        return mean, basis[:, :rmax], allocs, {"calib_tokens": n}
    dp_rows = min(int(spec.get("dp_rows", 32768)), n)
    coeffs = (rows[:dp_rows].float() - mean) @ basis
    t0 = time.time()
    tables = kvtc.block_error_tables(coeffs)
    col_energy = (coeffs.double() ** 2).sum(0).cpu().numpy()
    log(f"{side}: block error tables on {dp_rows} rows in {time.time() - t0:.1f}s")
    dp_targets = sorted(set(float(x) for x in spec.get("dp_targets", targets)))
    max_budget = kvtc.budget_for_ratio(p, min(dp_targets))
    t0 = time.time()
    dp = kvtc.dp_allocate(col_energy, tables, max_budget)
    log(f"{side}: DP up to {max_budget} bits/row in {time.time() - t0:.1f}s")
    for t in dp_targets:
        blocks = kvtc.backtrack(dp, kvtc.budget_for_ratio(p, t))
        allocs[f"{t:g}"] = blocks
        nz = sum(b for _, b, q in blocks if q != kvtc.NONE)
        log(f"{side}: target {t:g}x -> {kvtc.allocation_bits(blocks)} bits/row, {nz} coordinates kept, "
            f"rel. error {dp['best'][p, kvtc.budget_for_ratio(p, t)] / dp['best'][0, 0]:.4f}")
    rmax = max([s + b for blocks in allocs.values() for s, b, q in blocks if q != kvtc.NONE] or [0])
    return mean, basis[:, :rmax], allocs, {"calib_tokens": n, "dp_rows": dp_rows}


def write_entry(out_dir: Path, spec: dict, info: dict, sides: dict, targets: list[float]):
    out_dir.mkdir(parents=True, exist_ok=True)
    allocations = []
    names = sorted(sides["key"][2].keys(), key=float)
    for name in names:
        allocations.append({
            "dp_target": float(name),
            "key": [list(b) for b in sides["key"][2][name]],
            "value": [list(b) for b in sides["value"][2][name]],
        })
    config = {
        "format": "kvtc-v1",
        "model_info": info,
        "remove_rope": not spec.get("keep_rope", False),
        "rate_control": bool(spec.get("rate_control", False)),
        "rate_margin": float(spec.get("rate_margin", 0.01)),
        "targets": targets,
        "allocations": allocations,
        "fit": {s: sides[s][3] for s in ("key", "value")},
        "spec": spec,
    }
    for s in ("key", "value"):
        mean, basis = sides[s][0], sides[s][1]
        np.save(out_dir / f"{s}_mean.npy", mean.float().cpu().numpy())
        # fp16 storage of the basis (half the codec state; rounding error ~5e-4
        # relative, far below the quantization error at the evaluated ratios)
        np.save(out_dir / f"{s}_basis.npy", basis.half().cpu().numpy())
    (out_dir / "config.json").write_text(json.dumps(config, indent=1))
    (out_dir / "codec.json").write_text(json.dumps({"module": spec.get("module", "method/codec_kvtc.py")}, indent=1))
    (out_dir / "DONE").write_text("ok\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(WORKSPACE / "data/downloads/Qwen2.5-1.5B-Instruct"))
    ap.add_argument("--corpus", default=str(WORKSPACE / "data/corpora/calibration.json"))
    ap.add_argument("--specs", required=True, nargs="+",
                    help="JSON file(s) (or inline JSON) with lists of {name, out, seed, ...} variant specs")
    ap.add_argument("--pool-tokens", type=int, default=320_000)
    ap.add_argument("--max-doc-tokens", type=int, default=4096)
    ap.add_argument("--min-doc-tokens", type=int, default=1024)
    ap.add_argument("--targets", type=float, nargs="+", default=[16.0, 32.0])
    ap.add_argument("--max-calib-tokens", type=int, default=0, help="(smoke tests) cap calib_tokens of every spec")
    ap.add_argument("--max-dp-rows", type=int, default=0, help="(smoke tests) cap dp_rows of every spec")
    args = ap.parse_args()

    specs = []
    for src in args.specs:
        specs += json.loads(Path(src).read_text()) if src.endswith(".json") else json.loads(src)
    for s in specs:
        if args.max_calib_tokens:
            s["calib_tokens"] = min(int(s.get("calib_tokens", 200_000)), args.max_calib_tokens)
        if args.max_dp_rows:
            s["dp_rows"] = min(int(s.get("dp_rows", 32768)), args.max_dp_rows)
    todo = [s for s in specs if not (WORKSPACE / s["out"] / "DONE").exists()]
    if not todo:
        log("all entries already calibrated")
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok, model = load_model(args.model)
    info0 = model_info(model)
    log(f"model_info {info0}; RoPE removal check rel. error {check_rope(model, info0):.2e}")
    docs = json.loads(Path(args.corpus).read_text())["documents"]
    need_rope_pool = any(s.get("keep_rope") for s in todo)
    pools, info = collect_pool(tok, model, docs, args.pool_tokens, args.max_doc_tokens,
                               args.min_doc_tokens, need_rope_pool)
    del model
    torch.cuda.empty_cache()
    for spec in todo:
        log(f"=== {spec['name']} -> {spec['out']}")
        sides = {}
        for side in ("key", "value"):
            pool = pools["key_rope"] if (side == "key" and spec.get("keep_rope")) else pools[side]
            sides[side] = fit_side(pool, spec, side, args.targets, int(spec.get("seed", 0)))
            torch.cuda.empty_cache()
        write_entry(WORKSPACE / spec["out"], spec, info, sides, args.targets)
        log(f"wrote {spec['out']}")
    log(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
