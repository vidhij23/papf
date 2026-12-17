#!/usr/bin/env python3
"""
Prepare the ANES experiment:
1. Persona discovery at min_cluster_size=25 (K in the paper's 8-19-adjacent
   range rather than the silhouette-max K=2, which is a discrete-feature
   artifact; both reported).
2. Persona profiles mu_k, DPS assignment, moral-foundation activation,
   steering instructions (Appendix G).
3. Stratified respondent sample for the 4-condition GPT-5.4 run.
Outputs experiment_plan.json with one entry per (respondent, condition).
"""
import pandas as pd
import numpy as np
import json
import os
import sys
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import umap
import hdbscan

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import papf_lib as P

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
N_SAMPLE = 250
SEED = 42

df = pd.read_csv(os.path.join(OUT_DIR, 'psi_features.csv'))
SPS_EXCLUDE = ['authority_deference', 'loyalty_foundation', 'authority_foundation']
cluster_cols = [c for c in df.columns
                if c not in ('vote_choice', *SPS_EXCLUDE) and not c.startswith('demo_')]
all_feature_cols = [c for c in df.columns if c != 'vote_choice' and not c.startswith('demo_')]

# ---------------------------------------------------------------- clustering
X_scaled = StandardScaler().fit_transform(df[cluster_cols].values)
reducer = umap.UMAP(n_components=9, n_neighbors=25, min_dist=0.1, random_state=SEED)
X_umap = reducer.fit_transform(X_scaled)

clusterer = hdbscan.HDBSCAN(min_cluster_size=25, min_samples=10)
labels = clusterer.fit_predict(X_umap)
if (labels == -1).any():
    mask = labels >= 0
    nn = NearestNeighbors(n_neighbors=1).fit(X_umap[mask])
    ml = labels[mask]
    for i in np.where(labels == -1)[0]:
        labels[i] = ml[nn.kneighbors([X_umap[i]], return_distance=False)[0][0]]
df['persona_id'] = labels
K = df['persona_id'].nunique()
print(f"Personas: K={K}, sizes={df['persona_id'].value_counts().sort_index().to_dict()}")

# ------------------------------------------------- persona profiles + mapping
# Normalize features to [0,1] within-dataset for threshold rules
norm = {}
for c in all_feature_cols:
    lo, hi = df[c].min(), df[c].max()
    norm[c] = (lambda v, lo=lo, hi=hi: 0.5 if hi == lo else (v - lo) / (hi - lo))

mu = {}          # raw persona means
mu_norm = {}     # normalized persona means
for pid, g in df.groupby('persona_id'):
    mu[pid] = {c: float(g[c].mean()) for c in all_feature_cols}
    mu_norm[pid] = {c: float(norm[c](g[c].mean())) for c in all_feature_cols}

foundations = P.activate_foundations(mu_norm)

persona_meta = {}
for pid in sorted(mu):
    dps = P.assign_dps(mu_norm[pid])
    mr_high = mu_norm[pid].get('motivated_reasoning', 0) > 0.65
    instr = P.build_steering_instructions(dps, foundations[pid], motivated_high=mr_high)
    # short label from strongest normalized features
    top = sorted(all_feature_cols, key=lambda c: abs(mu_norm[pid][c] - 0.5), reverse=True)[:2]
    label = "+".join(t.replace('_foundation', '').replace('_', '-') for t in top)
    persona_meta[pid] = {
        'persona_type': f"P{pid}:{label}",
        'size': int((df['persona_id'] == pid).sum()),
        'dps': dps,
        'foundations': foundations[pid],
        'instructions': instr,
        'mu_norm': mu_norm[pid],
    }
    print(f"  P{pid} ({persona_meta[pid]['size']:>4d}) dps={dps:<12s} "
          f"foundations={foundations[pid]} label={label}")

# ------------------------------------------------------------------ sampling
rng = np.random.default_rng(SEED)
sample_idx = []
for (pid, vote), g in df.groupby(['persona_id', 'vote_choice']):
    n = max(1, round(N_SAMPLE * len(g) / len(df)))
    sample_idx.extend(rng.choice(g.index.values, size=min(n, len(g)), replace=False))
sample_idx = sorted(sample_idx)[:N_SAMPLE + 20]
sample = df.loc[sample_idx]
print(f"\nSampled {len(sample)} respondents "
      f"(vote mix: {sample['vote_choice'].value_counts().to_dict()})")

# z-context for top-k profile ranking (population z-scores)
pop_mean = df[all_feature_cols].mean()
pop_std = df[all_feature_cols].std().replace(0, 1)

# ------------------------------------------------------------- prompt plans
plan = []
for idx, row in sample.iterrows():
    pid = int(row['persona_id'])
    meta = persona_meta[pid]
    z_ctx = {f: (lambda v, f=f: (v - pop_mean[f]) / pop_std[f]) for f in all_feature_cols}

    sys_v, usr_v = P.build_prompt_vanilla(row)
    sys_p, usr_p = P.build_prompt_papf(
        row, all_feature_cols, meta['persona_type'], meta['dps'],
        meta['foundations'], meta['instructions'], z_context=z_ctx)
    sys_g, usr_g = P.build_prompt_generic_steering(row)
    sys_c, usr_c = P.build_prompt_continuous(row, all_feature_cols)

    for cond, (s, u) in {
        'vanilla': (sys_v, usr_v),
        'papf': (sys_p, usr_p),
        'generic_steering': (sys_g, usr_g),
        'continuous_profile': (sys_c, usr_c),
    }.items():
        plan.append({
            'respondent_idx': int(idx),
            'persona_id': pid,
            'condition': cond,
            'true_vote': row['vote_choice'],
            'system': s,
            'user': u,
        })

with open(os.path.join(OUT_DIR, 'experiment_plan.json'), 'w') as f:
    json.dump({
        'model': 'gpt-5.4',
        'temperature': 0.7,
        'n_respondents': len(sample),
        'n_calls': len(plan),
        'K_personas': K,
        'persona_meta': {str(k): {kk: vv for kk, vv in v.items() if kk != 'mu_norm'}
                         for k, v in persona_meta.items()},
        'calls': plan,
    }, f, indent=1)

df.to_csv(os.path.join(OUT_DIR, 'psi_features_with_personas_k25.csv'), index=False)
print(f"\nSaved experiment_plan.json ({len(plan)} calls) and psi_features_with_personas_k25.csv")
