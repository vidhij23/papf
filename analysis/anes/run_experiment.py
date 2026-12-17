#!/usr/bin/env python3
"""
Execute the ANES experiment against gpt-5.4.
Resumable: completed (respondent_idx, condition) pairs in responses.jsonl are
skipped on rerun. Run with --pilot N to only do the first N calls.
"""
import json
import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), '.env'))
from openai import OpenAI

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
if '--dir' in sys.argv:
    OUT_DIR = sys.argv[sys.argv.index('--dir') + 1]
PLAN_PATH = os.path.join(OUT_DIR, 'experiment_plan.json')

# Provider/model overrides for cross-model runs (E1b). Defaults preserve the
# original GPT-5.4 behavior exactly: responses.jsonl in OUT_DIR, OpenAI API.
#   --provider fireworks        -> Fireworks' OpenAI-compatible endpoint
#   --model <id>                -> override the plan's model
#   --tag <short-name>          -> responses land in responses_<tag>.jsonl
PROVIDER = sys.argv[sys.argv.index('--provider') + 1] if '--provider' in sys.argv else 'openai'
MODEL_OVERRIDE = sys.argv[sys.argv.index('--model') + 1] if '--model' in sys.argv else None
TAG = sys.argv[sys.argv.index('--tag') + 1] if '--tag' in sys.argv else None
RESP_PATH = os.path.join(OUT_DIR, f'responses_{TAG}.jsonl' if TAG else 'responses.jsonl')

MAX_WORKERS = 8
# Fireworks' current lineup are hybrid-reasoning models: reasoning streams to a
# separate reasoning_content field and counts against max_tokens, so they need
# more headroom than GPT-5.4's visible-CoT 700.
MAX_TOKENS = 4000 if PROVIDER == 'fireworks' else 700

with open(PLAN_PATH) as f:
    plan = json.load(f)

MODEL = MODEL_OVERRIDE or plan['model']
TEMPERATURE = plan['temperature']
calls = plan['calls']

pilot_n = None
if '--pilot' in sys.argv:
    pilot_n = int(sys.argv[sys.argv.index('--pilot') + 1])

done = set()
if os.path.exists(RESP_PATH):
    with open(RESP_PATH) as f:
        for line in f:
            try:
                r = json.loads(line)
                done.add((r['respondent_idx'], r['condition']))
            except json.JSONDecodeError:
                pass

todo = [c for c in calls if (c['respondent_idx'], c['condition']) not in done]
if pilot_n:
    todo = todo[:pilot_n]
print(f"Provider={PROVIDER} Model={MODEL} temp={TEMPERATURE} | "
      f"{len(done)} done, {len(todo)} to run -> {os.path.basename(RESP_PATH)}")

# --- Fireworks IDs for the paper's two open-weight models -------------------
# Table 3 reports Llama-3.3-70B-Instruct and Mixtral-8x7B-Instruct. Both were
# served by Fireworks when the paper was written and both have since been
# retired from the catalogue (verified: a 62-model listing in Dec 2026 contains
# no match for 'llama-3.3', 'llama-v3p3', 'mixtral' or 'mistral'). The IDs are
# kept here so the attempt is documented and so the run works again if Fireworks
# ever restores them; `--provider fireworks --model llama-3.3-70b` resolves
# through this table.
#
# Until then the only route to these rows is local weights on a GPU -
# see cluster/run_mixtral_grid.py, which reads the same experiment_plan.json.
FIREWORKS_ALIASES = {
    'llama-3.3-70b':  'accounts/fireworks/models/llama-v3p3-70b-instruct',
    'llama-v3p3-70b': 'accounts/fireworks/models/llama-v3p3-70b-instruct',
    'mixtral-8x7b':   'accounts/fireworks/models/mixtral-8x7b-instruct',
    'mixtral':        'accounts/fireworks/models/mixtral-8x7b-instruct',
}
RETIRED_NOTE = ("NOTE: '%s' was retired from the Fireworks catalogue. Expect a "
                "404/model-not-found. Use cluster/run_mixtral_grid.py with local "
                "weights instead (Mixtral is Apache-2.0 and ungated; "
                "Llama-3.3-70B requires an accepted HuggingFace licence).")

if PROVIDER == 'fireworks':
    fw_key = os.environ.get('FIREWORKS_API_KEY')
    if not fw_key:
        sys.exit("FIREWORKS_API_KEY not set in .env")
    if MODEL in FIREWORKS_ALIASES:
        print(RETIRED_NOTE % MODEL, file=sys.stderr)
        MODEL = FIREWORKS_ALIASES[MODEL]
    elif not MODEL.startswith('accounts/'):
        MODEL = f"accounts/fireworks/models/{MODEL}"
    client = OpenAI(api_key=fw_key, base_url="https://api.fireworks.ai/inference/v1")
else:
    client = OpenAI()
write_lock = threading.Lock()
counter = {'ok': 0, 'fail': 0}


def run_one(call):
    for attempt in range(4):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": call['system']},
                    {"role": "user", "content": call['user']},
                ],
                temperature=TEMPERATURE,
                max_completion_tokens=MAX_TOKENS,
            )
            msg = r.choices[0].message
            text = msg.content or ""
            rec = {
                'respondent_idx': call['respondent_idx'],
                'persona_id': call['persona_id'],
                'condition': call['condition'],
                'true_vote': call['true_vote'],
                'response': text,
                'completion_tokens': r.usage.completion_tokens,
                'model': r.model,
            }
            # Hybrid-reasoning models (Fireworks lineup) return the reasoning
            # trace separately; keep it for the PAS(answer)-vs-PAS(reasoning)
            # analysis and the reasoning-token compute analysis.
            reasoning = getattr(msg, 'reasoning_content', None)
            if reasoning:
                rec['reasoning'] = reasoning
            with write_lock:
                with open(RESP_PATH, 'a') as f:
                    f.write(json.dumps(rec) + "\n")
                counter['ok'] += 1
                n = counter['ok'] + counter['fail']
                if n % 25 == 0:
                    print(f"  {n}/{len(todo)} done ({counter['fail']} failed)", flush=True)
            return True
        except Exception as e:
            wait = 2 ** attempt * 2
            if attempt == 3:
                with write_lock:
                    counter['fail'] += 1
                print(f"  FAILED r={call['respondent_idx']} cond={call['condition']}: "
                      f"{type(e).__name__} {str(e)[:120]}", flush=True)
                return False
            time.sleep(wait)


t0 = time.time()
with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
    futures = [ex.submit(run_one, c) for c in todo]
    for _ in as_completed(futures):
        pass

print(f"\nComplete: {counter['ok']} ok, {counter['fail']} failed, "
      f"{time.time()-t0:.0f}s elapsed. Responses -> {RESP_PATH}")
