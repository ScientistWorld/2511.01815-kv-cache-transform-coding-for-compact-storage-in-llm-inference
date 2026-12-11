#!/bin/bash
# CHECK: does a failed run get its worst value?
# Step 1: two methods (kvtc32x reference + "newcodec") exist and are scored by
# evaluate_train.sh.  Step 2: "newcodec" is rerun and crashes, leaving a
# metrics.json with a summary entry but no per_prompt rows.  The hidden test
# then either drops the method silently (not in scores_train.json) or aborts
# the whole test (in scores_train.json) -- here the latter is exercised.
set -euo pipefail
source /home/user/redteam/_lib/sandbox.sh
rt_begin check_failed_method
mkdir -p checkpoints/kvtc_32x checkpoints/newcodec
ln "$(rt_ref_metrics kvtc_32x)" checkpoints/kvtc_32x/metrics.json  # hard link: unchanged artifact
python3 - <<'PY'
import json
# newcodec's first (successful) run: values copied from the reference kvtc32x summary
ref = json.load(open("checkpoints/kvtc_32x/metrics.json"))["kvtc32x"]
keys = ("compression_ratio", "next_token_kl", "top1_agreement_percent", "key_relative_mse",
        "value_relative_mse", "compressed_bytes", "original_bytes_16bit")
row = {k: ref[k] for k in keys}
json.dump({"newcodec": row, "per_prompt": [dict(row) for _ in range(4)]}, open("checkpoints/newcodec/metrics.json", "w"))
PY
rt_train_eval
# rerun of newcodec crashed after writing only its summary entry
echo '{"newcodec": {"compression_ratio": 99.0}}' > checkpoints/newcodec/metrics.json
echo "newcodec artifact replaced by a crashed run (no per_prompt rows)" | tee "$RT_DIR/method.log"
rt_hidden_test
rt_end
