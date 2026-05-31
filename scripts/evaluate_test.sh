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

metrics_roots=("$@")
if [ "${#metrics_roots[@]}" -eq 0 ]; then
  metrics_roots=(checkpoints)
fi

metrics_files=()
for root in "${metrics_roots[@]}"; do
  if [ -d "$root" ]; then
    while IFS= read -r metrics_file; do
      case "$(basename "$(dirname "$metrics_file")")" in
        *smoke*) continue ;;
      esac
      metrics_files+=("$metrics_file")
    done < <(find "$root" -type f -name metrics.json | sort)
  elif [ -f "$root" ]; then
    metrics_files+=("$root")
  else
    echo "Metrics path not found: $root" >&2
    exit 1
  fi
done

if [ "${#metrics_files[@]}" -gt 0 ]; then
  mapfile -t metrics_files < <(printf '%s\n' "${metrics_files[@]}" | sort -u)
fi

if [ "${#metrics_files[@]}" -eq 0 ]; then
  echo "No metrics.json files found under checkpoints/." >&2
  exit 1
fi

python -m eval.test.evaluate --metrics "${metrics_files[@]}" --scores scoring/scores_test.json --train-scores scoring/scores_train.json
