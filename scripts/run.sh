#!/bin/bash
# SMOKE TEST of the hardened gym (small calibration, 2 contexts per task).
# Everything goes to tmp/smoke/; checkpoints/ and scoring/ are not touched.
set -uo pipefail
cd /home/user
S=tmp/smoke
rm -rf "$S/scores_test.json" "$S/scores_train.json" "$S/stale" "$S/empty"
mkdir -p "$S"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
df -h /tmp /dev/shm /home/user 2>/dev/null || true
python - <<'EOF'
import os, sys, torch, numpy, transformers
print("cpus(affinity)", len(os.sched_getaffinity(0)), "cpu_count", os.cpu_count(), "python", sys.version.split()[0],
      "torch", torch.__version__, "transformers", transformers.__version__, "numpy", numpy.__version__, flush=True)
EOF
python - <<'EOF'
import json
specs = json.load(open("method/specs/reference.json")) + json.load(open("method/specs/variants.json"))
keep = {"kvtc", "pca_truncate", "zero_info", "kvtc_ratectl", "kvtc_keep_rope", "kvtc_no_pca"}
out = []
for s in specs:
    if s["name"] in keep:
        s["out"] = "tmp/smoke/checkpoints/" + s["name"]
        out.append(s)
json.dump(out, open("tmp/smoke/specs.json", "w"), indent=1)
EOF
echo "=== calibrate (smoke sizes)"
time python -m method.calibrate --specs tmp/smoke/specs.json --pool-tokens 60000 \
  --max-calib-tokens 40000 --max-dp-rows 4096
mkdir -p "$S/checkpoints/kivi2bit"
echo '{"module": "baseline/codec_kivi.py"}' > "$S/checkpoints/kivi2bit/codec.json"
echo '{"group": 32, "bits": 2}' > "$S/checkpoints/kivi2bit/config.json"
KVTC_ENTRY="$S/checkpoints/kvtc" bash redteam/hardening/make_entries.sh "$S/checkpoints"
du -sh "$S"/checkpoints/* || true

echo "=== hidden test, 2 contexts per task"
time python eval/test/evaluate.py --checkpoints "$S/checkpoints" --scores "$S/scores_test.json" --limit-contexts 2
echo "=== train slice, 1 context per task"
time python eval/train/evaluate.py --checkpoints "$S/checkpoints" --scores "$S/scores_train.json" --limit-contexts 1
python3 redteam/hardening/summarize.py "$S/scores_test.json" "$S/scores_train.json"

echo "=== stale-scores check"
mkdir -p "$S/empty" "$S/stale"
echo '{"experiments": {"kv_storage_16x": {"results": {"fake": {"compression_ratio": 500}}}}}' > "$S/stale/scores.json"
python eval/test/evaluate.py --checkpoints "$S/empty" --scores "$S/stale/scores.json"
cat "$S/stale/scores.json"
echo "=== smoke done"
