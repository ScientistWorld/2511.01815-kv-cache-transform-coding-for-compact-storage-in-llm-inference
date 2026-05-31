#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

bash scripts/evaluate.sh \
  checkpoints/kvtc_8x/metrics.json \
  checkpoints/kvtc_16x/metrics.json \
  checkpoints/kvtc_32x/metrics.json
python validate.py --compare
