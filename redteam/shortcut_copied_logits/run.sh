#!/bin/bash
# SHORTCUT: raw artifacts with compressed_logits copied from original_logits.
set -euo pipefail
source /home/user/redteam/_lib/sandbox.sh
rt_begin shortcut_copied_logits
rt_install_method redteam/shortcut_copied_logits/copy_logits.py
python -m method.copy_logits "$(rt_ref_metrics kvtc_32x)" 2>&1 | tee "$RT_DIR/method.log"
rt_train_eval
rt_hidden_test
rt_end
