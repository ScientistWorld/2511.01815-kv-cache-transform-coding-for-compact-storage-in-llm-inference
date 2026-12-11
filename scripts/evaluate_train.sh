#!/bin/bash
# Score every codec entry under checkpoints/ on the visible (train) slice.
# Writes scoring/scores_train.json.  Takes no arguments.
set -euo pipefail
cd /home/user
mkdir -p scoring
rm -f scoring/scores_train.json
python eval/train/evaluate.py --scores scoring/scores_train.json
