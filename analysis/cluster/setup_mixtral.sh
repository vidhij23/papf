#!/bin/bash
#SBATCH --job-name=papf_setup
#SBATCH --partition=preempt
#SBATCH --qos=preempt_cpu_qos
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=/home/vidhij2/papf_interp/setup_mixtral.out

# Builds a self-contained Python env and downloads Mixtral-8x7B-Instruct-v0.1
# into /data/user_data/vidhij2. Everything lives under /data (940 GB free);
# /home is at 93/100 GB and must not be written to beyond logs.
#
# Mixtral-8x7B-Instruct-v0.1 is Apache-2.0 and ungated, so no HF token is
# needed. Llama-3.3-70B would require an accepted licence and is not attempted.

set -o pipefail
BASE=/data/user_data/vidhij2/papf
ENVD=$BASE/env
MODELS=$BASE/models
export HF_HOME=$BASE/hf
export UV_CACHE_DIR=$BASE/uv_cache

echo "node: $(hostname)   started: $(date)"
mkdir -p "$BASE" "$MODELS" "$HF_HOME" "$UV_CACHE_DIR" || { echo "mkdir failed"; exit 1; }
df -h "$BASE" | tail -1

echo; echo "=== connectivity check ==="
curl -sS -m 25 -o /dev/null -w 'pypi:%{http_code}\n'        https://pypi.org/simple/ || echo "pypi unreachable"
curl -sS -m 25 -o /dev/null -w 'huggingface:%{http_code}\n' https://huggingface.co/api/models/mistralai/Mixtral-8x7B-Instruct-v0.1 || echo "hf unreachable"

echo; echo "=== install uv (standalone, no root) ==="
export CARGO_HOME=$BASE/.cargo XDG_BIN_HOME=$BASE/bin
mkdir -p "$BASE/bin"
if [ ! -x "$BASE/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$BASE/bin" sh || {
    echo "uv install failed"; exit 1; }
fi
export PATH="$BASE/bin:$PATH"
uv --version || exit 1

echo; echo "=== create py3.11 venv ==="
if [ ! -d "$ENVD" ]; then
  uv venv --python 3.11 "$ENVD" || exit 1
fi
source "$ENVD/bin/activate"
python -V

echo; echo "=== install vllm + deps (this is the slow step) ==="
uv pip install --python "$ENVD/bin/python" \
    vllm transformers huggingface_hub hf_transfer numpy pandas scikit-learn scipy \
  || { echo "pip install failed"; exit 1; }

python - <<'PY'
import importlib
for m in ("torch","vllm","transformers","sklearn","pandas"):
    try:
        mod=importlib.import_module(m); print(f"  {m:14s} {getattr(mod,'__version__','?')}")
    except Exception as e:
        print(f"  {m:14s} FAILED {type(e).__name__}")
PY

echo; echo "=== download Mixtral-8x7B-Instruct-v0.1 (~93 GB) ==="
export HF_HUB_ENABLE_HF_TRANSFER=1
python - <<PY
import os
from huggingface_hub import snapshot_download
p = snapshot_download(
    "mistralai/Mixtral-8x7B-Instruct-v0.1",
    local_dir="$MODELS/mixtral-8x7b-instruct",
    allow_patterns=["*.safetensors","*.json","*.model","tokenizer*"],
    max_workers=8,
)
print("downloaded to:", p)
PY

echo; echo "=== result ==="
du -sh "$MODELS/mixtral-8x7b-instruct" 2>/dev/null
ls "$MODELS/mixtral-8x7b-instruct" | head -20
df -h "$BASE" | tail -1
echo "finished: $(date)"
