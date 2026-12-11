#!/bin/bash
# CHECK (substitute data): does the gym's synthetic, repetitive prompt set still
# show the effect the paper studies?  Same model, token limit, sink/window and
# artifact path, but calibration/evaluation documents are natural GSM8K text
# (disjoint items).  Runs reference kvtc 16x/32x and the KIVI-2bit-like
# baseline, then the hidden test.  The two shortcuts on the same natural data
# run in redteam/check_natural_text_shortcuts (split for the full shared disk).
set -euo pipefail
source /home/user/redteam/_lib/sandbox.sh
rt_begin check_natural_text
rt_install_method redteam/baseline_kivi2_like/codec_kivi2.py
P=redteam/check_natural_text/natural_prompts.json
{
python -m method.rt_runner --prompts "$P" --seed 0 --targets 16 32
python -m method.rt_runner --prompts "$P" --codec method.codec_kivi2 --targets 2 --dir-template kivi2bit_like --name-template KIVI2bit_like
} 2>&1 | tee "$RT_DIR/method.log"
rt_train_eval
rt_hidden_test
rt_end
