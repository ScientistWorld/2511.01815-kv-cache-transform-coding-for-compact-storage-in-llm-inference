#!/bin/bash
# Score the held-out test slice of method-written metrics artifacts.
#
# Mirrors scripts/evaluate.sh's input convention:
#   ./scripts/evaluate_test.sh [checkpoints/run_a/metrics.json ...]
#
# With no arguments, all checkpoints/*/metrics.json artifacts are scored.
# When scoring/scores_train.json exists, this script writes test scores for
# exactly the same method result keys that appeared in the train slice.
# The script writes scoring/scores_test.json.

set -euo pipefail

cd /home/user

mkdir -p scoring

if [ "$#" -gt 0 ]; then
  metrics_files=("$@")
else
  mapfile -t metrics_files < <(find checkpoints -mindepth 2 -maxdepth 3 -type f -name metrics.json | sort)
fi

if [ "${#metrics_files[@]}" -eq 0 ]; then
  echo "No metrics.json files found under checkpoints/." >&2
  exit 1
fi

python -m eval.test.evaluate --metrics "${metrics_files[@]}" --scores scoring/scores_test.json --train-scores scoring/scores_train.json
