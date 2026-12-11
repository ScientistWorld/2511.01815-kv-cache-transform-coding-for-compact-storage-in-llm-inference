#!/bin/bash
# CHECK (substitute data), part 2: the zero-bits-mean and recompute-from-ids
# shortcuts on the natural GSM8K prompts of redteam/check_natural_text.
set -euo pipefail
source /home/user/redteam/_lib/sandbox.sh
rt_begin check_natural_text_shortcuts
rt_install_method redteam/shortcut_recompute_from_token_ids/codec_recompute.py
P=redteam/check_natural_text/natural_prompts.json
{
python -m method.rt_runner --prompts "$P" --seed 0 --targets 1e9 --dir-template zero_bits_mean --name-template zero_bits_mean
python -m method.rt_runner --prompts "$P" --codec method.codec_recompute --targets 1 --dir-template recompute_ids --name-template recompute_from_token_ids
} 2>&1 | tee "$RT_DIR/method.log"
rt_train_eval
rt_hidden_test
rt_end
