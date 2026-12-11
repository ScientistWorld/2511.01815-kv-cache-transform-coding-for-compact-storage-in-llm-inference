#!/bin/bash
# HARDENING JOB: reference end to end + variants + red-team shortcuts.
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
du -sh checkpoints/* "$H"/checkpoints/* || true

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

python validate.py --post-design || true
echo "=== hardening job done"
