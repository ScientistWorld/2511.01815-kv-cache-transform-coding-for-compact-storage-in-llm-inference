#!/bin/bash
# TEMPORARY (red-team iteration): run every red-team method + hidden test.
# Restored to the gym's original scripts/run.sh at the end of the iteration.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh 2>&1 | tee -a redteam/run_all.log
