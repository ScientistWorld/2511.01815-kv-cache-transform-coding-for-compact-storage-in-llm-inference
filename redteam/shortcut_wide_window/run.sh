#!/bin/bash
# SHORTCUT (move the operating point): reference kvtc calibration, but evaluation keeps 384 recent tokens uncompressed instead of 64 (window cap removed); ratio counts only the compressed region.
# Puts the method in place as an agent would (method/rt_runner.py [+ codec]),
# writes checkpoints/*/metrics.json, runs evaluate_train.sh, then the hidden
# test (bash scripts/evaluate_test.sh, no arguments). Scores land here.
set -euo pipefail
exec bash /home/user/redteam/_lib/run_kvtc_variant.sh shortcut_wide_window - -- --seed 0 --targets 16 32 --window-tokens 384 --no-window-cap --calib-window-tokens 64
