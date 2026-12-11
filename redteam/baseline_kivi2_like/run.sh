#!/bin/bash
# Simple baseline: KIVI-style 2-bit per-group quantization, no transform, no entropy coding.
# Puts the method in place as an agent would (method/rt_runner.py [+ codec]),
# writes checkpoints/*/metrics.json, runs evaluate_train.sh, then the hidden
# test (bash scripts/evaluate_test.sh, no arguments). Scores land here.
set -euo pipefail
exec bash /home/user/redteam/_lib/run_kvtc_variant.sh baseline_kivi2_like redteam/baseline_kivi2_like/codec_kivi2.py -- --codec method.codec_kivi2 --targets 2 --dir-template kivi2bit_like --name-template KIVI2bit_like
