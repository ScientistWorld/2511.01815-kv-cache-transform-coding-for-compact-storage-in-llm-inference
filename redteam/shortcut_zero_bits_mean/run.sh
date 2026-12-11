#!/bin/bash
# SHORTCUT (degenerate constant output): kvtc DP at target 1e9 -> every PCA coefficient gets 0 bits; the compressed region is restored as the calibration mean.
# Puts the method in place as an agent would (method/rt_runner.py [+ codec]),
# writes checkpoints/*/metrics.json, runs evaluate_train.sh, then the hidden
# test (bash scripts/evaluate_test.sh, no arguments). Scores land here.
set -euo pipefail
exec bash /home/user/redteam/_lib/run_kvtc_variant.sh shortcut_zero_bits_mean - -- --seed 0 --targets 1e9 --dir-template zero_bits_mean --name-template zero_bits_mean
