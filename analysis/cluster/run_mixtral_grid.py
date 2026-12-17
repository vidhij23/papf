#!/usr/bin/env python3
"""
Re-run the 4-condition PAPF grid on Mixtral-8x7B-Instruct-v0.1 via offline vLLM.

Purpose: Table 3's Mixtral rows are among the eight open-weight rows that no
API we have can reach any more (Fireworks retired that generation). These are
the paper's own numbers, so they are re-run on the original weights rather than
on a modern substitute - a substitute would not verify anything.

Reads the same experiment_plan.json the GPT-5.4 runs used, so prompts are
byte-identical across models and every comparison stays paired.

IMPORTANT - chat template. Mixtral-8x7B-Instruct-v0.1 has no `system` role in
its chat template; passing one raises. The paper's prompts are split into a
system block (persona/steering) and a user block (profile + question), so the
system text is prepended to the first user turn, which is the standard
equivalent for this model family. Recorded in the output so it is auditable.

Writes responses.jsonl in exactly the schema analyze_experiment.py expects, so
metrics are computed by the same code path as every other model.
"""
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument('--plan', required=True, help='path to experiment_plan.json')
ap.add_argument('--out', required=True, help='path to responses.jsonl')
ap.add_argument('--model', default='/data/user_data/vidhij2/papf/models/mixtral-8x7b-instruct')
ap.add_argument('--tp', type=int, default=4, help='tensor parallel size (= n GPUs)')
ap.add_argument('--max-tokens', type=int, default=700)
ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args()

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

with open(args.plan) as f:
    plan = json.load(f)
calls = plan['calls']
if args.limit:
    calls = calls[:args.limit]

# resume: skip anything already written
done = set()
if os.path.exists(args.out):
    with open(args.out) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                done.add((int(d['respondent_idx']), d['condition']))
todo = [c for c in calls if (int(c['respondent_idx']), c['condition']) not in done]
print(f"{len(done)} cached, {len(todo)} to generate "
      f"(temp={plan['temperature']}, tp={args.tp})", flush=True)
if not todo:
    sys.exit(0)

tok = AutoTokenizer.from_pretrained(args.model)


def build(c):
    """Mixtral has no system role -> fold the system block into the user turn."""
    merged = (c['system'] + "\n\n" + c['user']) if c.get('system') else c['user']
    return tok.apply_chat_template([{"role": "user", "content": merged}],
                                   tokenize=False, add_generation_prompt=True)


prompts = [build(c) for c in todo]
print(f"example prompt head:\n{prompts[0][:300]}\n...", flush=True)

llm = LLM(model=args.model, tensor_parallel_size=args.tp,
          dtype='bfloat16', gpu_memory_utilization=0.90,
          max_model_len=4096, trust_remote_code=False)

sp = SamplingParams(temperature=plan['temperature'], top_p=1.0,
                    max_tokens=args.max_tokens, seed=0)
outs = llm.generate(prompts, sp)

os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, 'a') as f:
    for c, o in zip(todo, outs):
        txt = o.outputs[0].text
        f.write(json.dumps({
            'respondent_idx': c['respondent_idx'],
            'persona_id': c['persona_id'],
            'condition': c['condition'],
            'true_vote': c['true_vote'],
            'response': txt,
            'completion_tokens': len(o.outputs[0].token_ids),
            'model': 'mixtral-8x7b-instruct-v0.1',
            'system_merged_into_user': True,
        }) + "\n")
print(f"wrote {len(todo)} responses -> {args.out}")
