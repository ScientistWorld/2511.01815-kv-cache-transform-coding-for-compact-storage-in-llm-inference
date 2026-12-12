#!/bin/bash
# Reproduce the reference end to end (GPU): calibrate kvtc and the baselines,
# score them on the visible slice (scoring/scores_train.json, scores.json) and
# the hidden test (scoring/scores_test.json), then validate.
# The hardening runs (variants + red-team shortcuts) are in
# redteam/hardening/run_hardening.sh.
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
