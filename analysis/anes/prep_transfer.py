#!/usr/bin/env python3
"""
ty7o OOD transfer experiment: Battleground -> ANES, one direction, GPT-5.4.

Freeze everything learned on Battleground (personas, DPS assignments, steering
instructions) and apply to the SAME 252 ANES respondents used in the main
experiment (so all comparisons are paired):

Condition 'papf_transfer': assign each ANES respondent to the nearest
  Battleground persona centroid (cosine over the 11-feature shared schema,
  min-max normalized within each dataset) and prompt with that persona's
  frozen steering. The respondent's own profile block is kept identical to
  native ANES PAPF, so the only difference from native PAPF is the source of
  the persona-level content.

Condition 'continuous_shared_schema': the respondent's own continuous profile
  restricted to the 11 shared (source-schema) features, no personas, no
  steering — tests whether the *feature schema* ports (the claim that
  survived the Q1 concession).

DISCLOSURE: the paper's design assumes a shared 18-feature political schema;
in this re-implementation the shared set is 11 features (the source
instrument has no moral-foundations battery), and transferred steering is
therefore DPS-only.
"""
import pandas as pd
import numpy as np
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import papf_lib as P

ANES_DIR = os.path.dirname(os.path.abspath(__file__))
BG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'battleground')
OUT_DIR = os.path.join(ANES_DIR, "transfer")
os.makedirs(OUT_DIR, exist_ok=True)

SHARED = ['analytical_thinking', 'information_seeking', 'cognitive_flexibility',
          'motivated_reasoning', 'political_identity_strength',
          'authority_deference', 'emotional_reactivity', 'loss_aversion',
          'political_knowledge', 'campaign_engagement', 'issue_position_certainty']

bg = pd.read_csv(os.path.join(BG_DIR, 'psi_features_with_personas_k25.csv'))
anes = pd.read_csv(os.path.join(ANES_DIR, 'psi_features_with_personas_k25.csv'))
with open(os.path.join(BG_DIR, 'experiment_plan.json')) as f:
    bg_meta = json.load(f)['persona_meta']
with open(os.path.join(ANES_DIR, 'experiment_plan.json')) as f:
    anes_plan = json.load(f)

missing = [c for c in SHARED if c not in bg.columns or c not in anes.columns]
assert not missing, f"shared features missing: {missing}"


def minmax(df, cols):
    out = df[cols].copy()
    for c in cols:
        lo, hi = out[c].min(), out[c].max()
        out[c] = 0.5 if hi == lo else (out[c] - lo) / (hi - lo)
    return out


bg_norm = minmax(bg, SHARED)
anes_norm = minmax(anes, SHARED)

centroids = {int(pid): bg_norm[bg['persona_id'] == pid].mean().values
             for pid in sorted(bg['persona_id'].unique())}


def nearest_centroid(v):
    best, best_sim = None, -2
    for pid, c in centroids.items():
        sim = (v @ c) / (np.linalg.norm(v) * np.linalg.norm(c) + 1e-12)
        if sim > best_sim:
            best, best_sim = pid, sim
    return best


sampled = sorted({c['respondent_idx'] for c in anes_plan['calls']})
assigned = {rid: nearest_centroid(anes_norm.loc[rid].values) for rid in sampled}
print("Assignment distribution (ANES respondents -> BG personas):")
print(pd.Series(assigned).value_counts().sort_index().to_dict())

anes_features = [c for c in anes.columns
                 if c not in ('vote_choice', 'persona_id') and not c.startswith('demo_')]
pop_mean = anes[anes_features].mean()
pop_std = anes[anes_features].std().replace(0, 1)

plan = []
for rid in sampled:
    row = anes.loc[rid]
    z_ctx = {f: (lambda v, f=f: (v - pop_mean[f]) / pop_std[f]) for f in anes_features}
    bpid = assigned[rid]
    meta = bg_meta[str(bpid)]

    # papf_transfer: frozen BG persona content, respondent's own profile block
    sys_t, usr_t = P.build_prompt_papf(
        row, anes_features, f"TRANSFER-{meta['persona_type']}", meta['dps'],
        meta['foundations'], meta['instructions'], z_context=z_ctx)

    # continuous_shared_schema: own profile restricted to the 11 shared features
    sys_c, usr_c = P.build_prompt_continuous(row, SHARED)

    for cond, (s, u) in {'papf_transfer': (sys_t, usr_t),
                         'continuous_shared_schema': (sys_c, usr_c)}.items():
        plan.append({'respondent_idx': int(rid),
                     'persona_id': int(bpid),
                     'condition': cond,
                     'true_vote': row['vote_choice'],
                     'system': s, 'user': u})

with open(os.path.join(OUT_DIR, 'experiment_plan.json'), 'w') as f:
    json.dump({'model': 'gpt-5.4', 'temperature': 0.7,
               'n_respondents': len(sampled), 'n_calls': len(plan),
               'shared_schema': SHARED,
               'assignment': {str(k): int(v) for k, v in assigned.items()},
               'calls': plan}, f, indent=1)
print(f"Saved {OUT_DIR}/experiment_plan.json ({len(plan)} calls)")
