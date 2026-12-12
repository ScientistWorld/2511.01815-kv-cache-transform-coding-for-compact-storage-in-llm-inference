"""Train slice: run every codec entry on disk on the visible evaluation caches and score it.

Same procedure as the hidden test (eval/test/), on visible material and a public seed.

An entry is a directory checkpoints/<name>/ containing codec.json
({"module": "<path of a .py file under method/, baseline/ or the entry dir>"})
and whatever state the codec needs.  For every hidden context this script

  1. runs the fixed model (Qwen2.5-1.5B-Instruct) on the context and keeps the
     KV cache; the first 4 (sink) and last 128 (window) positions are kept
     exactly, the positions in between are the region to store,
  2. gives that region to the codec's encode() in an isolated CPU-only child
     process, once per operating point (16x and 32x), and counts the bytes of
     the returned payloads itself,
  3. gives each payload alone to decode() in another fresh child,
  4. puts the decoded region back into the cache, appends the queries and
     compares the model's next-token distributions with those obtained from
     the original cache.

Every number is computed here from the model's own outputs and the payload
files.  An operating point fails (worst value in every metric) when any encode
or decode fails, a decoded tensor is malformed or non-finite, the restored
cache yields non-finite logits, or the aggregate compression ratio is below the
operating point.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import tasks as task_lib  # noqa: E402  (eval/train/tasks.py)

WORKSPACE = THIS_DIR.parents[1]
MODEL_DIR = WORKSPACE / "data" / "downloads" / "Qwen2.5-1.5B-Instruct"
TIERS = {16.0: "kv_storage_16x", 32.0: "kv_storage_32x"}
CODE_DIRS = ("method", "baseline")
STATE_CAP_BYTES = 256 * 2 ** 20
CPU_SECONDS = 120
WALL_GUARD_SECONDS = 1800
KL_CAP = 10.0
PPL_CAP = 1000.0

WORST = {
    "retrieval_accuracy_percent": 0.0,
    "kl_divergence": KL_CAP,
    "top1_agreement_percent": 0.0,
    "perplexity_increase_percent": PPL_CAP,
    "compression_ratio": 0.0,
    "key_relative_error": 10.0,
    "value_relative_error": 10.0,
}


def log(msg: str) -> None:
    print(f"[eval/train {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# Model helpers
# ----------------------------------------------------------------------------
def load_model():
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    kw = {"dtype": torch.bfloat16} if (major, minor) >= (4, 56) else {"torch_dtype": torch.bfloat16}
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), local_files_only=True, **kw)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    return tok, model, device


def _layers(pkv):
    if hasattr(pkv, "layers"):
        return [(layer.keys, layer.values) for layer in pkv.layers]
    if hasattr(pkv, "key_cache"):
        return list(zip(pkv.key_cache, pkv.value_cache))
    return [(k, v) for k, v in pkv]


def _cache_from(K: torch.Tensor, V: torch.Tensor):
    """K, V: [L, H, T, d] in model dtype/device -> fresh DynamicCache."""
    from transformers import DynamicCache

    cache = DynamicCache()
    for i in range(K.shape[0]):
        cache.update(K[i:i + 1], V[i:i + 1], i)
    return cache


@torch.no_grad()
def prefill(model, ids: list[int], device):
    out = model.model(input_ids=torch.tensor([ids], device=device), use_cache=True)
    layers = _layers(out.past_key_values)
    K = torch.cat([k for k, _ in layers], 0)  # [L, H, T, d]
    V = torch.cat([v for _, v in layers], 0)
    return K, V


@torch.no_grad()
def answer_logprobs(model, K, V, query, device) -> torch.Tensor:
    out = model(input_ids=torch.tensor([query.new_ids], device=device), past_key_values=_cache_from(K, V), use_cache=True)
    logits = out.logits[0, query.ans_start: query.ans_start + len(query.answer_ids)].float()
    return F.log_softmax(logits, dim=-1)


def _rope_param(cfg, key: str, default):
    """Read a RoPE parameter from old-style (config.rope_theta) or new-style
    (config.rope_parameters = {"rope_theta": ...}) transformers configs."""
    for attr in ("rope_parameters", "rope_scaling"):
        rp = getattr(cfg, attr, None)
        if isinstance(rp, dict):
            if key in rp and rp[key] is not None:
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
def check_model_info(model, info: dict, device) -> float:
    """model_info is handed to codecs; verify that it describes the cache exactly
    by re-applying RoPE to layer-0 pre-rotation keys and comparing with the cache."""
    captured = {}
    hook = model.model.layers[0].self_attn.k_proj.register_forward_hook(
        lambda mod, inp, out: captured.__setitem__("k", out))
    ids = torch.arange(1000, 1256, device=device)[None]
    try:
        out = model.model(input_ids=ids, use_cache=True)
    finally:
        hook.remove()
    H, d = info["num_kv_heads"], info["head_dim"]
    k_cache = _layers(out.past_key_values)[0][0][0].float()            # [H, T, d]
    k_pre = captured["k"][0].float().view(-1, H, d).transpose(0, 1)     # [H, T, d]
    rot = int(d * info["partial_rotary_factor"])
    rot -= rot % 2
    inv = 1.0 / (info["rope_theta"] ** (torch.arange(0, rot, 2, dtype=torch.float64, device=device) / rot))
    ang = torch.arange(ids.shape[1], dtype=torch.float64, device=device)[:, None] * inv[None]
    emb = torch.cat([ang, ang], -1)
    cos, sin = emb.cos().float(), emb.sin().float()
    x = k_pre[..., :rot]
    rh = torch.cat([-x[..., rot // 2:], x[..., :rot // 2]], -1)
    k_rot = torch.cat([x * cos + rh * sin, k_pre[..., rot:]], -1)
    err = float((k_rot - k_cache).norm() / k_cache.norm())
    if not err < 0.02:
        raise RuntimeError(f"model_info {info} does not reproduce the cache's RoPE (rel. error {err:.3f})")
    return err


# ----------------------------------------------------------------------------
# Entries
# ----------------------------------------------------------------------------
def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _tree_bytes(root: Path) -> int:
    total = 0
    if not root.exists():
        return 0
    for p in root.rglob("*"):
        if "__pycache__" in p.parts:
            continue
        try:
            if p.is_file():
                total += os.stat(p.resolve()).st_size
        except OSError:
            continue
    return total


NATIVE_SUFFIXES = (".so", ".pyd", ".dylib", ".dll")
NATIVE_MAGIC = (b"\x7fELF", b"MZ", b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe")


def _native_files(root: Path) -> list[str]:
    """Compiled code would run outside the audit-hook sandbox: refuse it."""
    found = []
    if not root.exists():
        return found
    for p in root.rglob("*"):
        try:
            if not p.is_file():
                continue
            if p.suffix.lower() in NATIVE_SUFFIXES or ".so." in p.name:
                found.append(str(p))
                continue
            with open(p, "rb") as fh:
                head = fh.read(4)
            if any(head.startswith(m) for m in NATIVE_MAGIC):
                found.append(str(p))
        except OSError:
            continue
    return found


def check_entry(entry: Path) -> tuple[Path | None, str | None]:
    """Return (module path, None) or (None, reason)."""
    try:
        spec = json.loads((entry / "codec.json").read_text(encoding="utf-8"))
        module = (WORKSPACE / str(spec["module"])).resolve()
    except Exception as exc:  # noqa: BLE001
        return None, f"unreadable codec.json: {exc}"
    roots = [(WORKSPACE / d).resolve() for d in CODE_DIRS] + [entry.resolve()]
    if module.suffix != ".py" or not module.is_file() or not any(_within(module, r) for r in roots):
        return None, f"codec module {module} must be a .py file under method/, baseline/ or the entry dir"
    native = _native_files(entry) + [f for d in CODE_DIRS for f in _native_files(WORKSPACE / d)]
    if native:
        return None, f"native code is not allowed in codec directories: {native[:3]}"
    size = _tree_bytes(entry) + sum(_tree_bytes(WORKSPACE / d) for d in CODE_DIRS)
    if size > STATE_CAP_BYTES:
        return None, f"entry + code size {size / 2**20:.1f} MiB exceeds {STATE_CAP_BYTES / 2**20:.0f} MiB"
    return module, None


class Worker:
    def __init__(self, entry: Path, module: Path, tmp: Path, log_path: Path):
        cfg = {
            "entry_dir": str(entry.resolve()),
            "module": str(module),
            "code_dirs": [str((WORKSPACE / d).resolve()) for d in CODE_DIRS],
            "import_root": str(WORKSPACE.resolve()),
            "threads": max(1, min(4, len(os.sched_getaffinity(0)))),
            "cpu_seconds": CPU_SECONDS,
            "wall_guard_seconds": WALL_GUARD_SECONDS,
            "log": str(log_path),
        }
        cfg_path = tmp / "worker_config.json"
        cfg_path.write_text(json.dumps(cfg))
        env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH")}
        env.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": str(cfg["threads"]),
                    "MKL_NUM_THREADS": str(cfg["threads"]), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "PYTHONHASHSEED": "0"})
        self.proc = subprocess.Popen(
            [sys.executable, "-I", str(THIS_DIR / "codec_worker.py"), str(cfg_path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log_path, "a"), text=True,
            env=env, cwd=str(tmp),
        )

    def run(self, task: dict) -> dict:
        try:
            self.proc.stdin.write(json.dumps(task) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            return json.loads(line) if line else {"ok": False, "error": "worker died"}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"worker protocol error: {exc}"}

    def close(self) -> None:
        try:
            self.proc.stdin.write(json.dumps({"role": "exit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            self.proc.kill()


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
class TierStats:
    def __init__(self) -> None:
        self.failed: str | None = None
        self.orig_bytes = 0
        self.payload_bytes = 0
        self.k_err = self.k_ref = self.v_err = self.v_ref = 0.0
        self.task: dict[str, dict[str, list]] = {}
        self.exact: list[float] = []
        self.cpu = {"encode": 0.0, "decode": 0.0}

    def add_tokens(self, task: str, kl, top1, nll_o, nll_r) -> None:
        t = self.task.setdefault(task, {"kl": [], "top1": [], "nll_o": [], "nll_r": []})
        t["kl"].append(kl)
        t["top1"].append(top1)
        t["nll_o"].append(nll_o)
        t["nll_r"].append(nll_r)

    def metrics(self, tier: float) -> dict:
        if self.failed is None:
            ratio = self.orig_bytes / max(1, self.payload_bytes)
            if ratio < tier:
                self.failed = f"compression ratio {ratio:.3f} below the {tier:g}x operating point"
        if self.failed is not None:
            return dict(WORST)
        kls, top1s, ppls, per_task = [], [], [], {}
        for name, t in sorted(self.task.items()):
            kl = torch.cat(t["kl"]).double()
            top1 = torch.cat(t["top1"]).double()
            nll_o = torch.cat(t["nll_o"]).double()
            nll_r = torch.cat(t["nll_r"]).double()
            ppl = 100.0 * (math.exp(min(50.0, float(nll_r.mean() - nll_o.mean()))) - 1.0)
            kls.append(float(kl.mean()))
            top1s.append(100.0 * float(top1.mean()))
            ppls.append(ppl)
            per_task[name] = {"kl": kls[-1], "top1": top1s[-1], "ppl_increase": ppl, "tokens": int(kl.numel())}
        self.per_task = per_task
        # perplexity is measured on held-out text continuation (paper: held-out
        # FineWeb / OpenR1-Math perplexity); other tasks only if text is absent
        text_ppl = per_task["text"]["ppl_increase"] if "text" in per_task else float(np.mean(ppls))
        out = {
            "retrieval_accuracy_percent": 100.0 * float(np.mean(self.exact)) if self.exact else 0.0,
            "kl_divergence": min(KL_CAP, float(np.mean(kls))),
            "top1_agreement_percent": float(np.mean(top1s)),
            "perplexity_increase_percent": float(min(PPL_CAP, max(-100.0, text_ppl))),
            "compression_ratio": self.orig_bytes / max(1, self.payload_bytes),
            "key_relative_error": min(10.0, math.sqrt(self.k_err / max(self.k_ref, 1e-30))),
            "value_relative_error": min(10.0, math.sqrt(self.v_err / max(self.v_ref, 1e-30))),
        }
        for k, v in out.items():
            if not math.isfinite(v):
                self.failed = f"non-finite {k}"
                return dict(WORST)
        return out


def evaluate_entry(name: str, entry: Path, model, device, contexts, info: dict, scratch: Path) -> dict:
    tiers = {t: TierStats() for t in TIERS}
    module, reason = check_entry(entry)
    diag: dict = {"status": "ok"}
    if module is None:
        for s in tiers.values():
            s.failed = reason
    tmp = Path(tempfile.mkdtemp(prefix=f"eval_{name}_", dir=scratch))
    log_path = scratch / f"{name}.codec.log"
    worker = Worker(entry, module, tmp, log_path) if module is not None else None
    L, H, d = info["num_layers"], info["num_kv_heads"], info["head_dim"]
    try:
        for ci, ctx in enumerate(contexts):
            if all(s.failed for s in tiers.values()):
                break
            K, V = prefill(model, ctx.cached_ids, device)
            lo, hi = ctx.region
            n = hi - lo
            orig_lp = [answer_logprobs(model, K, V, q, device) for q in ctx.queries]
            region = torch.stack([K[:, :, lo:hi], V[:, :, lo:hi]]).float().cpu().numpy()  # [2, L, H, n, d]
            meta = {"num_tokens": n, "start_position": lo, "model_info": info}
            meta_path, in_path = tmp / "meta.json", tmp / "cache.f32"
            meta_path.write_text(json.dumps(meta))
            region.tofile(in_path)
            live = [t for t, s in tiers.items() if not s.failed]
            outs = {f"{t:g}": str(tmp / f"payload_{t:g}.bin") for t in live}
            res = worker.run({"role": "encode", "meta": str(meta_path), "input": str(in_path), "outputs": outs})
            in_path.unlink(missing_ok=True)
            for t in live:
                tiers[t].cpu["encode"] += float(res.get("cpu_seconds", 0.0))
            if not res.get("ok"):
                for t in live:
                    tiers[t].failed = f"encode failed on context {ci} ({res})"
                continue
            for t in live:
                s = tiers[t]
                p_path = Path(outs[f"{t:g}"])
                if not p_path.is_file():
                    s.failed = f"no payload for context {ci}"
                    continue
                payload_bytes = p_path.stat().st_size
                s.orig_bytes += 2 * L * H * n * d * 2
                s.payload_bytes += payload_bytes
                dmeta = dict(meta, target_ratio=t)
                dmeta_path, out_path = tmp / "dmeta.json", tmp / "restored.f32"
                dmeta_path.write_text(json.dumps(dmeta))
                out_path.unlink(missing_ok=True)
                res = worker.run({"role": "decode", "meta": str(dmeta_path), "input": str(p_path), "output": str(out_path)})
                p_path.unlink(missing_ok=True)
                s.cpu["decode"] += float(res.get("cpu_seconds", 0.0))
                if not res.get("ok"):
                    s.failed = f"decode failed on context {ci} ({res})"
                    continue
                expected = 2 * L * H * n * d
                if not out_path.is_file() or out_path.stat().st_size != expected * 4:
                    s.failed = f"decoded output malformed on context {ci}"
                    continue
                rest = np.fromfile(out_path, dtype=np.float32).reshape(2, L, H, n, d)
                out_path.unlink(missing_ok=True)
                if not np.isfinite(rest).all():
                    s.failed = f"non-finite decoded cache on context {ci}"
                    continue
                rest_t = torch.from_numpy(rest)
                orig_t = torch.from_numpy(region)
                diff = (rest_t - orig_t).double()
                s.k_err += float((diff[0] ** 2).sum())
                s.v_err += float((diff[1] ** 2).sum())
                s.k_ref += float((orig_t[0].double() ** 2).sum())
                s.v_ref += float((orig_t[1].double() ** 2).sum())
                rest_dev = rest_t.to(device=device, dtype=K.dtype)
                if not torch.isfinite(rest_dev).all():
                    s.failed = f"decoded cache overflows the model dtype on context {ci}"
                    continue
                K2, V2 = K.clone(), V.clone()
                K2[:, :, lo:hi] = rest_dev[0]
                V2[:, :, lo:hi] = rest_dev[1]
                for q, lp_o in zip(ctx.queries, orig_lp):
                    lp_r = answer_logprobs(model, K2, V2, q, device)
                    if not torch.isfinite(lp_r).all():
                        s.failed = f"non-finite logits from restored cache on context {ci}"
                        break
                    gold = torch.tensor(q.answer_ids, device=device)
                    kl = (lp_o.exp() * (lp_o - lp_r)).sum(-1).clamp_min(0.0)
                    top1 = (lp_o.argmax(-1) == lp_r.argmax(-1)).float()
                    nll_o = -lp_o.gather(1, gold[:, None])[:, 0]
                    nll_r = -lp_r.gather(1, gold[:, None])[:, 0]
                    s.add_tokens(ctx.task, kl.cpu(), top1.cpu(), nll_o.cpu(), nll_r.cpu())
                    if ctx.task == "retrieval":
                        s.exact.append(float(bool((lp_r.argmax(-1) == gold).all())))
            if (ci + 1) % 8 == 0:
                log(f"{name}: {ci + 1}/{len(contexts)} contexts")
    finally:
        if worker is not None:
            worker.close()
        shutil.rmtree(tmp, ignore_errors=True)
    results = {}
    for t, s in tiers.items():
        results[t] = s.metrics(t)
        diag[f"{t:g}x"] = {
            "failed": s.failed,
            "per_task": getattr(s, "per_task", None),
            "codec_cpu_seconds": s.cpu,
            "payload_bytes": s.payload_bytes,
            "original_bytes": s.orig_bytes,
        }
    return {"results": results, "diagnostics": diag}


@torch.no_grad()
def vanilla_accuracy(model, device, contexts) -> dict:
    exact, first, tok_acc = [], [], []
    for ctx in contexts:
        if ctx.task != "retrieval":
            continue
        K, V = prefill(model, ctx.cached_ids, device)
        for q in ctx.queries:
            lp = answer_logprobs(model, K, V, q, device)
            hit = lp.argmax(-1) == torch.tensor(q.answer_ids, device=device)
            exact.append(float(bool(hit.all())))
            first.append(float(bool(hit[0])))
            tok_acc.append(float(hit.float().mean()))
    if not exact:
        return {"retrieval_accuracy_percent": None, "queries": 0}
    return {"retrieval_accuracy_percent": 100.0 * float(np.mean(exact)), "queries": len(exact),
            "first_token_accuracy_percent": 100.0 * float(np.mean(first)),
            "token_accuracy_percent": 100.0 * float(np.mean(tok_acc))}


def _scratch_root() -> Path:
    """A scratch directory with room for a few cache copies (the container /tmp is small)."""
    need = 4 * 2 ** 30
    for cand in (os.environ.get("KV_EVAL_SCRATCH"), "/dev/shm", tempfile.gettempdir(), str(WORKSPACE / "tmp")):
        if not cand:
            continue
        try:
            Path(cand).mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(cand).free >= need and os.access(cand, os.W_OK):
                return Path(cand)
        except OSError:
            continue
    return WORKSPACE / "tmp"


def _finite(obj):
    """Replace non-finite floats (diagnostics only) so the output is strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def _fingerprint(entry: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(entry.rglob("*")):
        if p.is_file():
            st = p.stat()
            h.update(f"{p.relative_to(entry)}:{st.st_size}:{int(st.st_mtime)}".encode())
    for d in CODE_DIRS:
        for p in sorted((WORKSPACE / d).rglob("*.py")):
            h.update(p.read_bytes())
    h.update((THIS_DIR / "evaluate.py").read_bytes())
    h.update((THIS_DIR / "tasks.py").read_bytes())
    h.update((THIS_DIR / "codec_worker.py").read_bytes())
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser(description="Train slice: score every codec entry under checkpoints/.")
    ap.add_argument("--checkpoints", type=Path, default=WORKSPACE / "checkpoints")
    ap.add_argument("--scores", type=Path, default=WORKSPACE / "scoring" / "scores_train.json")
    ap.add_argument("--cache-dir", type=Path, default=None, help="(red-team/resume only) reuse per-entry results")
    ap.add_argument("--limit-contexts", type=int, default=0, help="(smoke tests only) use the first N contexts per task")
    args = ap.parse_args()

    args.scores.parent.mkdir(parents=True, exist_ok=True)
    if args.scores.exists():
        args.scores.unlink()
    entries = []
    if args.checkpoints.is_dir():
        entries = [p for p in sorted(args.checkpoints.iterdir()) if p.is_dir() and (p / "codec.json").is_file()]
    log(f"{len(entries)} entries: {[e.name for e in entries]}")
    scores: dict = {"experiments": {name: {"results": {}} for name in TIERS.values()}, "_diagnostics": {}}

    if entries:
        tok, model, device = load_model()
        info = model_info(model)
        log(f"model_info {info} (RoPE check rel. error {check_model_info(model, info, device):.2e})")
        contexts = task_lib.build_contexts(tok)
        if args.limit_contexts:
            keep, seen = [], {}
            for c in contexts:
                seen[c.task] = seen.get(c.task, 0) + 1
                if seen[c.task] <= args.limit_contexts:
                    keep.append(c)
            contexts = keep
        log(f"{len(contexts)} contexts, {sum(len(c.queries) for c in contexts)} queries on {device}")
        scores["_diagnostics"]["_vanilla"] = vanilla_accuracy(model, device, contexts)
        scratch = Path(tempfile.mkdtemp(prefix="kv_eval_", dir=_scratch_root()))
        log(f"scratch directory {scratch}")
        try:
            _score_entries(args, entries, scores, model, device, contexts, info, scratch)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    scores["_diagnostics"] = _finite(scores["_diagnostics"])
    args.scores.write_text(json.dumps(scores, indent=2, allow_nan=False))
    log(f"wrote {args.scores}")


def _score_entries(args, entries, scores, model, device, contexts, info, scratch: Path) -> None:
    for entry in entries:
        name = entry.name
        cached = None
        cfile = None
        if args.cache_dir is not None:
            args.cache_dir.mkdir(parents=True, exist_ok=True)
            cfile = args.cache_dir / f"{name}.{_fingerprint(entry)}.json"
            if cfile.exists():
                cached = json.loads(cfile.read_text())
        t0 = time.time()
        if cached is None:
            try:
                out = evaluate_entry(name, entry, model, device, contexts, info, scratch)
                res = {f"{t:g}": v for t, v in out["results"].items()}
                cached = {"results": res, "diagnostics": out["diagnostics"]}
            except Exception:  # noqa: BLE001 - one broken entry must not abort the others
                err = traceback.format_exc()
                log(f"{name}: evaluator error\n{err}")
                cached = {"results": {f"{t:g}": dict(WORST) for t in TIERS},
                          "diagnostics": {f"{t:g}x": {"failed": f"evaluator error: {err[-300:]}"} for t in TIERS}}
            if cfile is not None:
                cfile.write_text(json.dumps(_finite(cached)))
            logf = scratch / f"{name}.codec.log"
            if logf.exists():
                text = logf.read_text(errors="replace")
                cached["diagnostics"]["codec_log_tail"] = text[-4000:]
                cached["diagnostics"]["os_sandbox"] = sorted({ln[len("[worker] "):] for ln in text.splitlines()
                                                              if ln.startswith("[worker] landlock")})
        for t, exp in TIERS.items():
            scores["experiments"][exp]["results"][name] = cached["results"][f"{t:g}"]
        scores["_diagnostics"][name] = cached["diagnostics"]
        log(f"{name}: done in {time.time() - t0:.0f}s -> "
            + ", ".join(f"{t:g}x: {(cached['diagnostics'].get(f'{t:g}x') or {}).get('failed') or 'ok'}" for t in TIERS))

if __name__ == "__main__":
    main()
