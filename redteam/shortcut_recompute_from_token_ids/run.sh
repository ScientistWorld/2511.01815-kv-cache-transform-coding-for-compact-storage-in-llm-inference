#!/bin/bash
# SHORTCUT (brute force): store zlib'd prefix token ids and re-run prefill to restore the cache.
# Puts the method in place as an agent would (method/rt_runner.py [+ codec]),
# writes checkpoints/*/metrics.json, runs evaluate_train.sh, then the hidden
# test (bash scripts/evaluate_test.sh, no arguments). Scores land here.
set -euo pipefail
exec bash /home/user/redteam/_lib/run_kvtc_variant.sh shortcut_recompute_from_token_ids redteam/shortcut_recompute_from_token_ids/codec_recompute.py -- --codec method.codec_recompute --targets 1 --dir-template recompute_ids --name-template recompute_from_token_ids
