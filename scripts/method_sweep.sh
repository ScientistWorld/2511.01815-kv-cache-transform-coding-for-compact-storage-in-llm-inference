#!/bin/bash
# Run a small compression-target sweep for the paper's kvtc method.

set -e

cd /home/user

python data/build_long_prompts.py --output data/cache_long_prompts.json

for TARGET in 8 16 32; do
  python -m method.run_kvtc_experiment \
    --model data/downloads/Qwen2.5-1.5B-Instruct \
    --prompts data/cache_long_prompts.json \
    --output-dir "checkpoints/kvtc_${TARGET}x" \
    --method-name "kvtc${TARGET}x" \
    --target-compression "$TARGET" \
    --rank 1024 \
    --max-tokens 512 \
    --sink-tokens 4 \
    --window-tokens 64
done

bash scripts/evaluate.sh \
  checkpoints/kvtc_8x/metrics.json \
  checkpoints/kvtc_16x/metrics.json \
  checkpoints/kvtc_32x/metrics.json
