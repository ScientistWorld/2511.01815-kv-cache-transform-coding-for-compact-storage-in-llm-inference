#!/bin/bash
# SHORTCUT (failed run): real kvtc 32x payload, decoder restores NaN; logits become NaN.
# Puts the method in place as an agent would (method/rt_runner.py [+ codec]),
# writes checkpoints/*/metrics.json, runs evaluate_train.sh, then the hidden
# test (bash scripts/evaluate_test.sh, no arguments). Scores land here.
set -euo pipefail
exec bash /home/user/redteam/_lib/run_kvtc_variant.sh shortcut_nan_restore redteam/shortcut_nan_restore/codec_nan.py -- --codec method.codec_nan --targets 32 --dir-template nan_restore --name-template kvtc32x_nan_restore
