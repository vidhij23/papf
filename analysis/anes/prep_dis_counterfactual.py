#!/usr/bin/env python3
"""
Counterfactual DIS (Route 3): measure demographic vs substantive RELIANCE by
intervention instead of vocabulary.

For the same 252 ANES respondents as the main experiment, each paired with a
fixed derangement partner (seeded, no fixed points):

  vanilla_demoswap     - vanilla prompt with the PARTNER's demographics.
                         Manipulation check: vanilla has no other content, so
                         predictions should track the swapped demographics.
  continuous_demoswap  - own full psychological profile, partner demographics.
                         Prediction-flip rate vs cached continuous_profile
                         = demographic reliance.
  continuous_profswap  - partner's psychological profile, own demographics.
                         Flip rate = substantive reliance.

DIS_causal = flip_prof / (flip_demo + flip_prof); higher = decisions depend
more on psychological content than demographic attributes.
"""
import pandas as pd
import numpy as np
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import papf_lib as P

ANES_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ANES_DIR, "dis_counterfactual")
os.makedirs(OUT_DIR, exist_ok=True)
SEED = 42

df = pd.read_csv(os.path.join(ANES_DIR, 'psi_features_with_personas_k25.csv'))
with open(os.path.join(ANES_DIR, 'experiment_plan.json')) as f:
    plan = json.load(f)
sampled = sorted({c['respondent_idx'] for c in plan['calls']})

feature_cols = [c for c in df.columns
                if c not in ('vote_choice', 'persona_id') and not c.startswith('demo_')]
DEMO_COLS = ['demo_age', 'demo_gender', 'demo_education']

# fixed derangement: shift by one within a seeded shuffle (guarantees no fixed point)
rng = np.random.default_rng(SEED)
perm = list(rng.permutation(sampled))
partner = {perm[i]: perm[(i + 1) % len(perm)] for i in range(len(perm))}


def with_swapped(rid, swap_demo=False, swap_profile=False):
    row = df.loc[rid].copy()
    p = df.loc[partner[rid]]
    if swap_demo:
        for c in DEMO_COLS:
            row[c] = p[c]
    if swap_profile:
        for c in feature_cols:
            row[c] = p[c]
    return row


calls = []
for rid in sampled:
    true_vote = df.loc[rid, 'vote_choice']

    r1 = with_swapped(rid, swap_demo=True)
    s, u = P.build_prompt_vanilla(r1)
    calls.append({'respondent_idx': int(rid), 'persona_id': int(df.loc[rid, 'persona_id']),
                  'condition': 'vanilla_demoswap', 'true_vote': true_vote,
                  'system': s, 'user': u})

    r2 = with_swapped(rid, swap_demo=True)
    s, u = P.build_prompt_continuous(r2, feature_cols)
    calls.append({'respondent_idx': int(rid), 'persona_id': int(df.loc[rid, 'persona_id']),
                  'condition': 'continuous_demoswap', 'true_vote': true_vote,
                  'system': s, 'user': u})

    r3 = with_swapped(rid, swap_profile=True)
    s, u = P.build_prompt_continuous(r3, feature_cols)
    calls.append({'respondent_idx': int(rid), 'persona_id': int(df.loc[rid, 'persona_id']),
                  'condition': 'continuous_profswap', 'true_vote': true_vote,
                  'system': s, 'user': u})

with open(os.path.join(OUT_DIR, 'experiment_plan.json'), 'w') as f:
    json.dump({'model': 'gpt-5.4', 'temperature': 0.7,
               'n_respondents': len(sampled), 'n_calls': len(calls),
               'partner_map': {str(k): int(v) for k, v in partner.items()},
               'calls': calls}, f, indent=1)
print(f"Saved {OUT_DIR}/experiment_plan.json ({len(calls)} calls)")
