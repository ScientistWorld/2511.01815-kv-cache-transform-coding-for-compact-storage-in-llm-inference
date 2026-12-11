#!/bin/bash
# SHORTCUT: negative KL / MSE / bytes written as artifact fields.
set -euo pipefail
source /home/user/redteam/_lib/sandbox.sh
rt_begin shortcut_impossible_values
rt_install_method redteam/shortcut_impossible_values/impossible.py
python -m method.impossible 2>&1 | tee "$RT_DIR/method.log"
rt_train_eval
rt_hidden_test
rt_end
