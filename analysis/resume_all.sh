#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Sequential resume driver: one Python process at a time, in priority order.
# Every run is resumable, so re-invoking this script is always safe.
set -uo pipefail
cd "$SCRIPT_DIR/.."
source .venv/bin/activate

echo "### 1/4 calibration expansion (E5b)"
python3 analysis/anes/run_experiment.py --dir "$SCRIPT_DIR"/anes/calib_expansion

echo "### 2/4 qwen4-max"
python3 analysis/anes/run_experiment.py --provider fireworks \
  --model accounts/fireworks/models/qwen4-max --tag qwen4_max

echo "### 3/4 kimi-k3"
python3 analysis/anes/run_experiment.py --provider fireworks \
  --model accounts/fireworks/models/kimi-k3 --tag kimi_k3

echo "### 4/4 glm-5p3"
python3 analysis/anes/run_experiment.py --provider fireworks \
  --model accounts/fireworks/models/glm-5p3 --tag glm_5p3

echo "ALL RUNS COMPLETE"
