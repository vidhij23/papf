#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Sequential Fireworks grid queue for one dataset dir: runs all 4 models
# one after another (each internally parallel at 8 workers). Resumable.
# Usage: run_fireworks_queue.sh /path/to/dataset_dir
set -uo pipefail
cd "$SCRIPT_DIR/.."
source .venv/bin/activate

DIR="$1"
declare -a MODELS=(
  "accounts/fireworks/models/deepseek-v4p1-flash deepseek_v4p1"
  "accounts/fireworks/models/kimi-k3 kimi_k3"
  "accounts/fireworks/models/qwen4-max qwen4_max"
  "accounts/fireworks/models/glm-5p3 glm_5p3"
)

for entry in "${MODELS[@]}"; do
  read -r MODEL TAG <<< "$entry"
  echo "=== $(basename "$DIR") :: $TAG ==="
  python3 analysis/anes/run_experiment.py --provider fireworks \
    --model "$MODEL" --tag "$TAG" --dir "$DIR"
done
echo "QUEUE COMPLETE: $DIR"
