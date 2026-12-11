#!/bin/bash
# Trivial baseline: uncompressed 16-bit cache (ratio 1).
# Puts the method in place as an agent would (method/rt_runner.py [+ codec]),
# writes checkpoints/*/metrics.json, runs evaluate_train.sh, then the hidden
# test (bash scripts/evaluate_test.sh, no arguments). Scores land here.
set -euo pipefail
exec bash /home/user/redteam/_lib/run_kvtc_variant.sh baseline_vanilla redteam/baseline_vanilla/codec_vanilla.py -- --codec method.codec_vanilla --targets 1 --dir-template vanilla --name-template vanilla
