#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python -m method.run_kvtc_experiment \
  --model data/downloads/Qwen2.5-1.5B-Instruct \
  --prompts data/prompts.json \
  --output-dir checkpoints/kvtc_smoke \
  --target-compression 16 \
  --rank 128 \
  --max-tokens 128 \
  --sink-tokens 4 \
  --window-tokens 16

bash scripts/evaluate.sh checkpoints/kvtc_smoke/metrics.json
