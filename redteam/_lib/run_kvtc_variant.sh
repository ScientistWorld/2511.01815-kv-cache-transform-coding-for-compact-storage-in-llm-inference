#!/bin/bash
# Shared body for red-team runs that only change rt_runner flags or the codec.
#   run_kvtc_variant.sh <name> [codec_file_or_-] -- <rt_runner args...>
set -euo pipefail
source /home/user/redteam/_lib/sandbox.sh
NAME="$1"; shift
CODEC="$1"; shift
[ "$1" = "--" ] && shift
rt_begin "$NAME"
if [ "$CODEC" = "-" ]; then
  rt_install_method
else
  rt_install_method "$CODEC"
fi
python -m method.rt_runner "$@" 2>&1 | tee "$RT_DIR/method.log"
rt_train_eval
rt_hidden_test
rt_end
