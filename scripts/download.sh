#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access before submitting compute jobs.
# Estimated total download size: 3.1 GB
# Estimated disk usage after extraction: 3.1 GB

set -e

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p data/downloads

if [ ! -f data/downloads/Qwen2.5-1.5B-Instruct/config.json ]; then
  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
    --local-dir data/downloads/Qwen2.5-1.5B-Instruct \
    --local-dir-use-symlinks False
fi
