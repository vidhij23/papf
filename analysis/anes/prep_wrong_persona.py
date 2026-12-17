#!/usr/bin/env python3
"""
Wrong-persona control (paper Table 1): same PAPF prompt structure, but each
sampled respondent gets the persona whose centroid is FARTHEST from their own
(cosine distance in normalized feature space) — structurally correct,
content-wrong steering. Reuses the existing experiment sample so results are
paired with the other 4 conditions.
"""
import pandas as pd
import numpy as np
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import papf_lib as P

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(OUT_DIR, 'experiment_plan.json')) as f:
    plan = json.load(f)
persona_meta = plan['persona_meta']

df = pd.read_csv(os.path.join(OUT_DIR, 'psi_features_with_personas_k25.csv'))
feature_cols = [c for c in df.columns
                if c not in ('vote_choice', 'persona_id') and not c.startswith('demo_')]

# normalized persona centroids
norm = {}
for c in feature_cols:
    lo, hi = df[c].min(), df[c].max()
    norm[c] = (lambda v, lo=lo, hi=hi: 0.5 if hi == lo else (v - lo) / (hi - lo))
centroids = {}
for pid, g in df.groupby('persona_id'):
    centroids[pid] = np.array([norm[c](g[c].mean()) for c in feature_cols])

def farthest(pid):
    v = centroids[pid]
    dists = {q: 1 - (v @ w) / (np.linalg.norm(v) * np.linalg.norm(w) + 1e-12)
             for q, w in centroids.items() if q != pid}
    return max(dists, key=dists.get)

wrong_map = {pid: farthest(pid) for pid in centroids}
print("Wrong-persona mapping (own -> assigned):", wrong_map)

pop_mean = df[feature_cols].mean()
pop_std = df[feature_cols].std().replace(0, 1)

# reuse exactly the sampled respondents from the main plan
sampled = sorted({c['respondent_idx'] for c in plan['calls']})
calls = []
for idx in sampled:
    row = df.loc[idx]
    true_pid = int(row['persona_id'])
    wrong_pid = wrong_map[true_pid]
    meta = persona_meta[str(wrong_pid)]
    z_ctx = {f: (lambda v, f=f: (v - pop_mean[f]) / pop_std[f]) for f in feature_cols}
    sys_p, usr_p = P.build_prompt_papf(
        row, feature_cols, meta['persona_type'], meta['dps'],
        meta['foundations'], meta['instructions'], z_context=z_ctx)
    calls.append({
        'respondent_idx': int(idx),
        'persona_id': wrong_pid,
        'condition': 'wrong_persona',
        'true_vote': row['vote_choice'],
        'system': sys_p,
        'user': usr_p,
    })

out = {'model': plan['model'], 'temperature': plan['temperature'],
       'n_respondents': len(calls), 'n_calls': len(calls),
       'wrong_persona_mapping': {str(k): int(v) for k, v in wrong_map.items()},
       'calls': calls}
wrong_dir = os.path.join(OUT_DIR, 'wrong')
os.makedirs(wrong_dir, exist_ok=True)
path = os.path.join(wrong_dir, 'experiment_plan.json')
with open(path, 'w') as f:
    json.dump(out, f, indent=1)
print(f"Saved {path} ({len(calls)} calls) — run with --dir {wrong_dir}")
