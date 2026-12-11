#!/bin/bash
# Reproduce the reference end to end (GPU): calibrate kvtc and the baselines,
# then score them on the visible and hidden slices.
set -euo pipefail
cd /home/user
bash scripts/method.sh
bash scripts/baseline.sh kivi2bit
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh
python validate.py --post-design
