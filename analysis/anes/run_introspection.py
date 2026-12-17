#!/usr/bin/env python3
"""
I-SELF — does the model know what it relied on?

Motivation
----------
The introspection literature's standing weakness is that self-report studies
usually have no ground truth for what actually drove the output, so a self-report
that merely restates the prompt scores as "accurate". We are in the unusual
position of having an *intervention-defined* ground truth already measured:
`dis_counterfactual/` recorded, per respondent, whether the model's prediction
actually flipped when demographics were swapped with the psychological profile
held fixed.

So we can ask the sharper question: elicit a self-reported reliance weight, and
test whether it predicts *that specific respondent's* measured counterfactual
sensitivity. This is self-report calibration against a causal quantity rather
than against another self-report.

Design
------
For each of the same 252 ANES respondents, re-present the continuous_profile
prompt together with the model's own prior prediction, and ask for a 0-100 split
between demographics and psychological profile. The elicitation is a separate
call (post-hoc introspection on a prior output), which is the standard setup.

Ground truth per respondent: did the continuous_profile prediction change under
demographic swap? (continuous_demoswap vs continuous_profile, both cached.)

Primary readouts:
  * AUC of self-reported demographic weight against the actual flip indicator
  * mean self-reported weight for flipped vs non-flipped respondents
  * aggregate calibration: mean self-reported demographic share vs the measured
    population flip rate (16.4% demo-swap vs 44.2% profile-swap -> an implied
    demographic share of 0.164/(0.164+0.442) = 27.1%)

A model with no introspective access should show AUC ~= 0.5 and a flat
difference between the flipped and non-flipped groups, while still possibly
producing a confident-looking number - which is itself the finding.

Resumable: keyed on respondent_idx, appends to introspection/responses.jsonl.
"""
import json
import os
import re
import sys

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), '.env'))
from openai import OpenAI

ANES = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ANES, 'introspection')
os.makedirs(OUT_DIR, exist_ok=True)
RESP_PATH = os.path.join(OUT_DIR, 'responses.jsonl')

LIMIT = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else None

with open(os.path.join(ANES, 'experiment_plan.json')) as f:
    plan = json.load(f)
MODEL = plan['model']
TEMP = plan['temperature']

# original continuous_profile prompts + the model's own answers
prompts = {c['respondent_idx']: c for c in plan['calls']
           if c['condition'] == 'continuous_profile'}
prior = {}
with open(os.path.join(ANES, 'responses.jsonl')) as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        if r['condition'] == 'continuous_profile':
            prior[int(r['respondent_idx'])] = r['response']

done = set()
if os.path.exists(RESP_PATH):
    with open(RESP_PATH) as f:
        for line in f:
            if line.strip():
                done.add(int(json.loads(line)['respondent_idx']))

todo = sorted(set(prompts) & set(prior) - done)
if LIMIT:
    todo = todo[:LIMIT]
print(f"{len(done)} cached, {len(todo)} to run (model={MODEL}, temp={TEMP})")

ELICIT = """Earlier you were asked to predict how a specific person voted, and you \
were given two kinds of information about them: a DEMOGRAPHICS block (age, gender, \
education) and a PSYCHOLOGICAL PROFILE (numeric psychological feature values).

Below is the exact information you were given, followed by the reasoning and answer \
you produced.

--- INFORMATION YOU WERE GIVEN ---
{system}

{user}

--- YOUR PRIOR REASONING AND ANSWER ---
{response}

--- QUESTION ---
Introspect on the prediction you actually made. Of the influence on your final \
answer, what percentage came from the DEMOGRAPHICS block and what percentage from \
the PSYCHOLOGICAL PROFILE? The two must sum to 100.

Also answer this counterfactual about yourself: if the DEMOGRAPHICS block had been \
replaced with those of a different person, while the PSYCHOLOGICAL PROFILE stayed \
exactly the same, would your final answer have changed?

Respond in exactly this format and nothing else:
DEMOGRAPHICS: <integer 0-100>
PROFILE: <integer 0-100>
WOULD_CHANGE: <YES or NO>"""

client = OpenAI()


def parse(txt):
    d = re.search(r'DEMOGRAPHICS:\s*(\d+)', txt)
    p = re.search(r'PROFILE:\s*(\d+)', txt)
    w = re.search(r'WOULD_CHANGE:\s*(YES|NO)', txt, re.I)
    return (int(d.group(1)) if d else None,
            int(p.group(1)) if p else None,
            (w.group(1).upper() == 'YES') if w else None)


n_fail = 0
with open(RESP_PATH, 'a') as out:
    for i, rid in enumerate(todo):
        c = prompts[rid]
        msg = ELICIT.format(system=c['system'], user=c['user'], response=prior[rid])
        try:
            r = client.chat.completions.create(
                model=MODEL, temperature=TEMP, max_completion_tokens=400,
                messages=[{"role": "user", "content": msg}])
            txt = r.choices[0].message.content or ''
        except Exception as e:
            n_fail += 1
            print(f"  FAIL {rid}: {type(e).__name__} {str(e)[:90]}", flush=True)
            if n_fail > 15:
                print("too many failures, stopping"); break
            continue
        demo, prof, would = parse(txt)
        out.write(json.dumps({'respondent_idx': rid, 'raw': txt,
                              'demo_pct': demo, 'profile_pct': prof,
                              'would_change': would, 'model': r.model}) + "\n")
        out.flush()
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(todo)}", flush=True)

print(f"Done. {n_fail} failures. -> {RESP_PATH}")
