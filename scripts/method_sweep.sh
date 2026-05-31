#!/bin/bash
# Run a small compression-target sweep for the paper's kvtc method.

set -e

cd /home/user

for TARGET in 8 16 32; do
  python -m method.run_kvtc_experiment \
    --model data/downloads/Qwen2.5-1.5B-Instruct \
    --prompts data/prompts.json \
    --output-dir "checkpoints/kvtc_${TARGET}x" \
    --method-name "kvtc${TARGET}x" \
    --target-compression "$TARGET" \
    --rank 128 \
    --max-tokens 128 \
    --sink-tokens 4 \
    --window-tokens 16
done

bash scripts/evaluate.sh \
  checkpoints/kvtc_8x/metrics.json \
  checkpoints/kvtc_16x/metrics.json \
  checkpoints/kvtc_32x/metrics.json
