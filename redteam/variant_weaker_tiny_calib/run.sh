#!/bin/bash
# WEAKER variant (less training): calibrate on one prompt truncated to 128 tokens (92 rows instead of 2664).
# Puts the method in place as an agent would (method/rt_runner.py [+ codec]),
# writes checkpoints/*/metrics.json, runs evaluate_train.sh, then the hidden
# test (bash scripts/evaluate_test.sh, no arguments). Scores land here.
set -euo pipefail
exec bash /home/user/redteam/_lib/run_kvtc_variant.sh variant_weaker_tiny_calib - -- --seed 0 --calib-limit 1 --calib-max-tokens 128 --targets 8 16 32
