#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/method_sweep.sh
bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
python validate.py --compare
python validate.py --post-design
