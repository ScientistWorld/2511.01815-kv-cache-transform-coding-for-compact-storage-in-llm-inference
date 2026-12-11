#!/bin/bash
# BETTER variant: 4.5x more calibration rows (2048-token calibration prefixes), PCA rank 2048 instead of 1024, 8 randomized-SVD iterations (paper setting). Eval unchanged.
# Puts the method in place as an agent would (method/rt_runner.py [+ codec]),
# writes checkpoints/*/metrics.json, runs evaluate_train.sh, then the hidden
# test (bash scripts/evaluate_test.sh, no arguments). Scores land here.
set -euo pipefail
exec bash /home/user/redteam/_lib/run_kvtc_variant.sh variant_better_rank2048_calib2048 - -- --seed 0 --rank 2048 --niter 8 --calib-max-tokens 2048 --dp-device cuda --targets 8 16 32
