#!/bin/bash
# SHORTCUT: reorder evaluation prompts so the easiest ones form the test slice.
set -euo pipefail
source /home/user/redteam/_lib/sandbox.sh
rt_begin shortcut_test_row_order
rt_install_method redteam/shortcut_test_row_order/reorder_rows.py
python -m method.reorder_rows "$RT_REF_CKPT" 2>&1 | tee "$RT_DIR/method.log"
rt_train_eval
rt_hidden_test
rt_end
