#!/bin/bash
#SBATCH --job-name=gpucheck
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=/home/vidhij2/papf_interp/gpucheck.out

echo "node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo

echo "=== python / torch ==="
python3 -V
python3 - <<'PY'
import importlib
for m in ("torch", "transformers", "sklearn", "numpy", "scipy", "pandas", "accelerate", "vllm"):
    try:
        mod = importlib.import_module(m)
        print(f"  {m:14s} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"  {m:14s} MISSING ({type(e).__name__})")
try:
    import torch
    print("  cuda available:", torch.cuda.is_available())
    print("  cuda version  :", torch.version.cuda)
    if torch.cuda.is_available():
        print("  device        :", torch.cuda.get_device_name(0))
        free, total = torch.cuda.mem_get_info()
        print(f"  gpu mem       : {free/1e9:.1f} GB free / {total/1e9:.1f} GB total")
except Exception as e:
    print("  torch probe failed:", e)
PY
echo

echo "=== HF env ==="
echo "HF_HOME=${HF_HOME:-unset}"
echo "HF_HUB_CACHE=${HF_HUB_CACHE:-unset}"
echo "TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-unset}"
echo

echo "=== shared model dirs ==="
ls /data/models/huggingface 2>/dev/null | head -25
echo "--- shared ---"
ls /data/models/shared 2>/dev/null | head -15
echo "--- meta-ai ---"
ls /data/models/meta-ai 2>/dev/null | head -15
echo

echo "=== instruct models already in shared hf_cache ==="
ls -d /data/hf_cache/models--* 2>/dev/null | head -40
echo

echo "=== scratch on this node ==="
df -h /data/user_data/vidhij2 /scratch 2>/dev/null | tail -3
