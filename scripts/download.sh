#!/bin/bash
# Download all data and models needed for this environment (run on a node with
# internet access before submitting compute jobs).  Idempotent: every item is
# skipped when already present and fetched otherwise.
#
# Estimated total download size: 3.1 GB (model) + ~3 MB (text corpora)
# Estimated disk usage after extraction: 3.1 GB

set -e

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p data/downloads data/corpora

# Model: Qwen2.5-1.5B-Instruct (28 layers, 2 KV heads, head_dim 128).
if [ ! -f data/downloads/Qwen2.5-1.5B-Instruct/model.safetensors ]; then
  if command -v hf >/dev/null 2>&1; then
    hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir data/downloads/Qwen2.5-1.5B-Instruct
  else
    huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --local-dir data/downloads/Qwen2.5-1.5B-Instruct
  fi
fi

# Text corpora (FineWeb sample-10BT, OpenR1-Math-220k, GSM8K train) fetched from
# the Hugging Face datasets-server; writes data/corpora/{calibration,eval_train}.json
# only when they are missing.
if [ ! -f data/corpora/calibration.json ] || [ ! -f data/corpora/eval_train.json ]; then
  python3 -I data/build_corpora.py --out-dir data/corpora
fi
