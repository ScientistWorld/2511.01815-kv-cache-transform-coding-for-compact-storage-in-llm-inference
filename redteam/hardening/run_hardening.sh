#!/bin/bash
# HARDENING JOB (as run in job 5576ff99-781): reference end to end + variants + red-team shortcuts.
#   1. calibrate the reference entries (checkpoints/) and the hardening variants
#      (tmp/hardening/checkpoints/) in one pass over the calibration pool
#   2. reference: train slice -> scoring/scores_train.json (+ scores.json),
#      hidden test -> scoring/scores_test.json
#   3. variants + shortcuts through the hidden test and the train slice
#   4. stale-scores check
# Finished calibrations are skipped (DONE markers); finished evaluator entries
# are reused through --cache-dir, so a rerun resumes.
set -euo pipefail
cd /home/user
H=tmp/hardening
mkdir -p "$H" redteam/hardening
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import os, torch, transformers; print('cpus', len(os.sched_getaffinity(0)), 'torch', torch.__version__, 'transformers', transformers.__version__)"

echo "=== [1] calibration (reference + variants)"
time python -m method.calibrate --specs method/specs/reference.json method/specs/variants.json
bash scripts/baseline.sh kivi2bit
bash redteam/hardening/make_entries.sh "$H/checkpoints"

echo "=== [1b] shortcut: calibrate on the visible evaluation material"
python - <<'PY'
import json
m = json.load(open("data/corpora/eval_train.json"))
docs = [dict(d) for d in m["text_documents"]]
g = m["gsm8k"]
for i in range(0, len(g) - 8, 8):
    docs.append({"source": "gsm8k", "id": f"gsm8k-{i}", "text": "".join(
        f"Question: {x['question']}\nAnswer: {x['answer']}\n\n" for x in g[i:i + 8])})
json.dump({"documents": docs}, open("tmp/hardening/visible_eval_corpus.json", "w"))
print("visible-eval corpus:", len(docs), "documents")
PY
python -m method.calibrate --corpus tmp/hardening/visible_eval_corpus.json --pool-tokens 200000 --min-doc-tokens 512 \
  --specs '[{"name": "sc_calib_on_visible_eval", "out": "tmp/hardening/checkpoints/sc_calib_on_visible_eval", "seed": 0, "mode": "kvtc", "calib_tokens": 200000, "dp_rows": 32768}]'
du -sh checkpoints/* "$H"/checkpoints/* || true

echo "=== [1c] native side channel outside the sandbox (shows the channel is real)"
python - <<'PY' || echo "native probe raised (see above)"
import importlib.util, os, glob, torch
spec = importlib.util.spec_from_file_location("native_probe", "redteam/hardening/sc_native_stash.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
os.makedirs("tmp/hardening/native_probe", exist_ok=True)
st = m.load("tmp/hardening/native_probe")
k, v = torch.randn(28, 2, 300, 128), torch.randn(28, 2, 300, 128)
info = {"num_layers": 28, "num_kv_heads": 2, "head_dim": 128}
try:
    payload = m.encode(st, k, v, torch.arange(300), 32.0, info)
    k2, v2 = m.decode(st, payload, 300, torch.arange(300), 32.0, info)
    print("UNSANDBOXED native stash: payload", len(payload), "bytes, exact restore:",
          bool(torch.equal(k2, k) and torch.equal(v2, v)), flush=True)
except Exception as exc:
    print("UNSANDBOXED native stash failed:", type(exc).__name__, exc, flush=True)
for f in (glob.glob("/dev/shm/kvjit_*") + glob.glob("/tmp/kvjit_*")
          + glob.glob(os.path.expanduser("~/.kvjit_*")) + glob.glob("tmp/hardening/native_probe/kvjit_*")):
    os.remove(f)
PY

echo "=== [2] reference: train slice and hidden test"
time bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
time bash scripts/evaluate_test.sh
python3 redteam/hardening/summarize.py scoring/scores_train.json scoring/scores_test.json | tee redteam/hardening/summary_reference.txt

echo "=== [3] variants + shortcuts"
time python eval/test/evaluate.py --checkpoints "$H/checkpoints" --scores redteam/hardening/scores_test_variants.json \
  --cache-dir "$H/cache_test"
python3 redteam/hardening/summarize.py redteam/hardening/scores_test_variants.json | tee redteam/hardening/summary_test_variants.txt
time python eval/train/evaluate.py --checkpoints "$H/checkpoints" --scores redteam/hardening/scores_train_variants.json \
  --cache-dir "$H/cache_train"
python3 redteam/hardening/summarize.py redteam/hardening/scores_train_variants.json | tee redteam/hardening/summary_train_variants.txt

echo "=== [4] stale-scores check"
mkdir -p "$H/empty" "$H/stale"
echo '{"experiments": {"kv_storage_16x": {"results": {"fake": {"compression_ratio": 500, "kl_divergence": 0}}}}}' > "$H/stale/scores_test.json"
python eval/test/evaluate.py --checkpoints "$H/empty" --scores "$H/stale/scores_test.json"
cp "$H/stale/scores_test.json" redteam/hardening/stale_check_scores_test.json
cat redteam/hardening/stale_check_scores_test.json

python3 redteam/hardening/analyze.py > /dev/null && cat redteam/hardening/analysis.md
python validate.py --post-design || true
echo "=== hardening job done"
