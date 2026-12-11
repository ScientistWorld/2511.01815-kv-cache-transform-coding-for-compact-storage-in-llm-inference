#!/bin/bash
# Standard evaluation entry point: scores every codec entry under checkpoints/
# on the visible slice and writes scoring/scores.json (same numbers as
# scripts/evaluate_train.sh).  Uses only code in eval/.
set -euo pipefail
cd /home/user
mkdir -p scoring
python eval/train/evaluate.py --scores scoring/scores.json
