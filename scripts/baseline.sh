#!/bin/bash
# Set up baseline codec entries that need no calibration.
#   kivi2bit : KIVI-style 2-bit quantization (paper's quantization baseline, ~5x)
# Usage: bash scripts/baseline.sh [name]
set -euo pipefail
cd /home/user
name="${1:-kivi2bit}"
case "$name" in
  kivi2bit)
    mkdir -p checkpoints/kivi2bit
    echo '{"module": "baseline/codec_kivi.py"}' > checkpoints/kivi2bit/codec.json
    echo '{"group": 32, "bits": 2}' > checkpoints/kivi2bit/config.json
    ;;
  *) echo "unknown baseline $name" >&2; exit 1 ;;
esac
