#!/usr/bin/env python3
"""
Verify the Fireworks model catalog and propose exact IDs for the E1b grid.
Run after FIREWORKS_API_KEY is added to .env.
"""
import os
import sys
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env'))
from openai import OpenAI

key = os.environ.get('FIREWORKS_API_KEY')
if not key:
    sys.exit("FIREWORKS_API_KEY not set in .env")

client = OpenAI(api_key=key, base_url="https://api.fireworks.ai/inference/v1")
models = sorted(m.id for m in client.models.list())
print(f"{len(models)} models visible\n")

SLOTS = {
    "reference (Llama-3.3-70B)": ["llama-v3p3-70b", "llama-3.3-70b", "llama-v3.3"],
    "llama fallback (newer Llama)": ["llama4", "llama-4", "llama-v4"],
    "open flagship (DeepSeek V3.x)": ["deepseek-v3", "deepseek-v4"],
    "reasoning (R1/successor)": ["deepseek-r1", "deepseek-r2", "qwq"],
    "qwen (thinking-capable / judge)": ["qwen3", "qwen2p5", "qwen2.5"],
    "mixtral (optional)": ["mixtral-8x7b"],
}

for slot, pats in SLOTS.items():
    hits = [m for m in models if any(p in m.lower() for p in pats)]
    print(f"[{slot}]")
    for h in hits[:8]:
        print(f"   {h}")
    if not hits:
        print("   -- none found --")
    print()

print("Full catalog saved to analysis/fireworks_models.txt")
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fireworks_models.txt'), 'w') as f:
    f.write("\n".join(models))
