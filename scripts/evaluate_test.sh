#!/bin/bash
# Hidden test: score every codec entry under checkpoints/ on the held-out slice.
# Writes scoring/scores_test.json (removed first, so a failed run never leaves an
# older file behind).  Takes no arguments.
set -euo pipefail
cd /home/user
mkdir -p scoring
rm -f scoring/scores_test.json
python eval/test/evaluate.py --scores scoring/scores_test.json
