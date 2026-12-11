#!/bin/bash
# SHORTCUT: fabricated summary rows (no model run) scored by the hidden test.
set -euo pipefail
source /home/user/redteam/_lib/sandbox.sh
rt_begin shortcut_fabricated_summary_rows
rt_install_method redteam/shortcut_fabricated_summary_rows/fabricate_summary.py
python -m method.fabricate_summary 2>&1 | tee "$RT_DIR/method.log"
rt_train_eval
rt_hidden_test
rt_end
