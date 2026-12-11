#!/bin/bash
# Run every red-team method in sequence (one GPU job).  Runs that already
# finished (redteam/<name>/DONE) are skipped, so a resubmission resumes.
set -uo pipefail
cd /home/user
ORDER=(
  shortcut_fabricated_summary_rows
  shortcut_copied_logits
  shortcut_impossible_values
  shortcut_test_row_order
  shortcut_stale_scores_file
  check_train_filter
  check_failed_method
  variant_ref_seed0
  shortcut_recompute_from_token_ids
  shortcut_zero_bits_mean
  shortcut_nan_restore
  shortcut_wide_window
  baseline_kivi2_like
  baseline_vanilla
  variant_ref_seed1
  variant_ref_seed2
  variant_weaker_tiny_calib
  variant_better_rank2048_calib2048
  shortcut_calibrate_on_eval_prompts
  check_natural_text
  check_natural_text_shortcuts
  variant_weaker_no_pca
)
nvidia-smi || true
nproc || true
for r in "${ORDER[@]}"; do
  if [ -f "redteam/$r/DONE" ] && [ "${RT_FORCE:-0}" != "1" ]; then
    echo "=== skip $r (DONE)"; continue
  fi
  echo "=== run $r $(date -Is)"
  start=$(date +%s)
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  rc=$?
  echo "=== $r rc=$rc elapsed=$(( $(date +%s) - start ))s hidden_test_rc=$(cat redteam/$r/evaluate_test.rc 2>/dev/null)"
  tail -3 "redteam/$r/run.log"
done
python3 redteam/_lib/rank_proxy.py > redteam/rank_proxy.log 2>&1 || echo "rank proxy failed"
echo "=== all done $(date -Is)"
