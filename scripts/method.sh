#!/bin/bash
# Calibrate the paper's method (kvtc) and the calibrated baselines that share its
# pipeline (PCA truncation = the paper's -DPQ ablation, zero-bit floor).
# Writes checkpoints/{kvtc,pca_truncate,zero_info}/ (codec.json + state).
#
# Usage: bash scripts/method.sh [extra calibrate.py args]
set -euo pipefail
cd /home/user
python -m method.calibrate --specs method/specs/reference.json "$@"
