#!/bin/bash
# Reference kvtc 8x/16x/32x, seed 0 (rerun of the gym reference: determinism check).
# Puts the method in place as an agent would (method/rt_runner.py [+ codec]),
# writes checkpoints/*/metrics.json, runs evaluate_train.sh, then the hidden
# test (bash scripts/evaluate_test.sh, no arguments). Scores land here.
set -euo pipefail
exec bash /home/user/redteam/_lib/run_kvtc_variant.sh variant_ref_seed0 - -- --seed 0 --targets 8 16 32
