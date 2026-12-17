#!/usr/bin/env python3
"""
E5 expansion: enlarge the LLM-evaluated sample on ANES from 252 to 1000
respondents for the three calibration-critical conditions.

Why only these three and only ANES: the bootstrap adequacy check in
calibration_analysis.py found entropy-ratio and TVD already adequate at
N=252, but flagged the subgroup-discrimination statistic (an SD ratio, whose
denominator is unstable when true between-group spread is small) as EXPAND.
ANES is the flagship dataset and has the richest subgroup structure
(gender x education x age band x persona), so it is where the subgroup claim
has to hold.

The original 252 respondents are a subset of the new sample, and their cached
responses are copied into the expansion directory, so the runner skips them
and only the incremental respondents cost API calls.
"""
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import papf_lib as P

ANES_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ANES_DIR, "calib_expansion")
os.makedirs(OUT_DIR, exist_ok=True)

N_TARGET = 1000
SEED = 7
CONDITIONS = ('vanilla', 'papf', 'continuous_profile')

df = pd.read_csv(os.path.join(ANES_DIR, 'psi_features_with_personas_k25.csv'))
with open(os.path.join(ANES_DIR, 'experiment_plan.json')) as f:
    base_plan = json.load(f)
persona_meta = base_plan['persona_meta']
original = sorted({c['respondent_idx'] for c in base_plan['calls']})

feature_cols = [c for c in df.columns
                if c not in ('vote_choice', 'persona_id') and not c.startswith('demo_')]

# Superset sample: keep all original respondents, add more by the same
# persona x outcome stratification.
rng = np.random.default_rng(SEED)
selected = set(original)
for (pid, vote), g in df.groupby(['persona_id', 'vote_choice']):
    quota = max(1, round(N_TARGET * len(g) / len(df)))
    have = [i for i in g.index if i in selected]
    need = quota - len(have)
    if need > 0:
        pool = [i for i in g.index if i not in selected]
        if pool:
            selected.update(rng.choice(pool, size=min(need, len(pool)), replace=False).tolist())
sample_idx = sorted(selected)
sample = df.loc[sample_idx]

print(f"Expanded sample: {len(sample)} respondents "
      f"({len(original)} carried over, {len(sample) - len(original)} new)")
print(f"Outcome mix: {sample['vote_choice'].value_counts().to_dict()}")

pop_mean = df[feature_cols].mean()
pop_std = df[feature_cols].std().replace(0, 1)

calls = []
for idx, row in sample.iterrows():
    pid = int(row['persona_id'])
    meta = persona_meta[str(pid)]
    z_ctx = {f: (lambda v, f=f: (v - pop_mean[f]) / pop_std[f]) for f in feature_cols}

    built = {
        'vanilla': P.build_prompt_vanilla(row),
        'papf': P.build_prompt_papf(row, feature_cols, meta['persona_type'], meta['dps'],
                                    meta['foundations'], meta['instructions'], z_context=z_ctx),
        'continuous_profile': P.build_prompt_continuous(row, feature_cols),
    }
    for cond in CONDITIONS:
        s, u = built[cond]
        calls.append({'respondent_idx': int(idx), 'persona_id': pid, 'condition': cond,
                      'true_vote': row['vote_choice'], 'system': s, 'user': u})

with open(os.path.join(OUT_DIR, 'experiment_plan.json'), 'w') as f:
    json.dump({'model': base_plan['model'], 'temperature': base_plan['temperature'],
               'n_respondents': len(sample), 'n_calls': len(calls),
               'conditions': list(CONDITIONS), 'seed': SEED,
               'carried_over_from_base_plan': len(original),
               'persona_meta': persona_meta, 'calls': calls}, f, indent=1)

# Seed the expansion with the already-paid-for responses so the runner skips them.
src = os.path.join(ANES_DIR, 'responses.jsonl')
dst = os.path.join(OUT_DIR, 'responses.jsonl')
if os.path.exists(src) and not os.path.exists(dst):
    kept = 0
    with open(src) as fin, open(dst, 'w') as fout:
        for line in fin:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r['condition'] in CONDITIONS:
                fout.write(line)
                kept += 1
    print(f"Seeded {kept} cached responses into {os.path.basename(OUT_DIR)}/responses.jsonl")

remaining = len(calls) - sum(1 for _ in open(dst)) if os.path.exists(dst) else len(calls)
print(f"Plan: {len(calls)} calls total; ~{remaining} new API calls needed")
shutil.copy(os.path.join(ANES_DIR, 'rf_baseline_results.json'), OUT_DIR)
print(f"Saved {OUT_DIR}/experiment_plan.json")
