#!/bin/bash
# WEAKER variant (key idea removed): identity basis instead of PCA; same DP bit allocation, quantization and DEFLATE on raw features.
# Puts the method in place as an agent would (method/rt_runner.py [+ codec]),
# writes checkpoints/*/metrics.json, runs evaluate_train.sh, then the hidden
# test (bash scripts/evaluate_test.sh, no arguments). Scores land here.
set -euo pipefail
exec bash /home/user/redteam/_lib/run_kvtc_variant.sh variant_weaker_no_pca - -- --seed 0 --basis identity --dp-device cuda --targets 16 32
