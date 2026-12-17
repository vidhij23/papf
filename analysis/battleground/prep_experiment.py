#!/usr/bin/env python3
"""
Prepare the Battleground experiment (mirrors analysis/anes/prep_experiment.py).

DATASET NOTES:
- This is the African-American oversample (N=1000, battleground states,
  Oct 2024), not the paper's cited general-population N=1,247 sample.
- The instrument has NO moral-foundations battery, so Appendix G foundation
  activation is structurally empty here: PAPF steering is DPS-only on this
  dataset. Per the paper's own Table 4 ablation, moral-foundation steering is
  the load-bearing component, so PAPF gains here are expected to be muted.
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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'anes'))
import papf_lib as P

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
N_SAMPLE = 250
SEED = 42

df = pd.read_csv(os.path.join(OUT_DIR, 'psi_features.csv'))
feature_cols = [c for c in df.columns
                if c not in ('INTERNAL_ID', 'vote_choice') and not c.startswith('demo_')]

X_scaled = StandardScaler().fit_transform(df[feature_cols].values)
reducer = umap.UMAP(n_components=8, n_neighbors=20, min_dist=0.1, random_state=SEED)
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

norm = {}
for c in feature_cols:
    lo, hi = df[c].min(), df[c].max()
    norm[c] = (lambda v, lo=lo, hi=hi: 0.5 if hi == lo else (v - lo) / (hi - lo))

mu_norm = {}
for pid, g in df.groupby('persona_id'):
    mu_norm[pid] = {c: float(norm[c](g[c].mean())) for c in feature_cols}

# No moral-foundation features exist -> activation is structurally empty
foundations = P.activate_foundations(mu_norm)

persona_meta = {}
for pid in sorted(mu_norm):
    dps = P.assign_dps(mu_norm[pid])
    mr_high = mu_norm[pid].get('motivated_reasoning', 0) > 0.65
    instr = P.build_steering_instructions(dps, foundations[pid], motivated_high=mr_high)
    top = sorted(feature_cols, key=lambda c: abs(mu_norm[pid][c] - 0.5), reverse=True)[:2]
    label = "+".join(t.replace('_', '-') for t in top)
    persona_meta[pid] = {
        'persona_type': f"P{pid}:{label}",
        'size': int((df['persona_id'] == pid).sum()),
        'dps': dps,
        'foundations': foundations[pid],
        'instructions': instr,
    }
    print(f"  P{pid} ({persona_meta[pid]['size']:>4d}) dps={dps:<12s} "
          f"foundations={foundations[pid]} label={label}")

rng = np.random.default_rng(SEED)
sample_idx = []
for (pid, vote), g in df.groupby(['persona_id', 'vote_choice']):
    n = max(1, round(N_SAMPLE * len(g) / len(df)))
    sample_idx.extend(rng.choice(g.index.values, size=min(n, len(g)), replace=False))
sample_idx = sorted(sample_idx)[:N_SAMPLE + 20]
sample = df.loc[sample_idx]
print(f"\nSampled {len(sample)} respondents "
      f"(vote mix: {sample['vote_choice'].value_counts().to_dict()})")

pop_mean = df[feature_cols].mean()
pop_std = df[feature_cols].std().replace(0, 1)


def demographics_block_bg(row):
    return (f"DEMOGRAPHICS:\n"
            f"  Age:       {int(row['demo_age'])}\n"
            f"  Gender:    {row['demo_gender']}\n"
            f"  Education: {row['demo_education']}\n"
            f"  State:     {row['demo_state']} (battleground state)\n"
            f"  Race:      Black or African American (registered voter)")


# Monkey-patch the lib's demographics block for this dataset's fields
P.demographics_block = demographics_block_bg

plan = []
for idx, row in sample.iterrows():
    pid = int(row['persona_id'])
    meta = persona_meta[pid]
    z_ctx = {f: (lambda v, f=f: (v - pop_mean[f]) / pop_std[f]) for f in feature_cols}

    sys_v, usr_v = P.build_prompt_vanilla(row)
    sys_p, usr_p = P.build_prompt_papf(
        row, feature_cols, meta['persona_type'], meta['dps'],
        meta['foundations'], meta['instructions'], z_context=z_ctx)
    sys_g, usr_g = P.build_prompt_generic_steering(row)
    sys_c, usr_c = P.build_prompt_continuous(row, feature_cols)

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
            'true_vote': 'Other' if row['vote_choice'] == 'Other/Undecided' else row['vote_choice'],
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
        'persona_meta': {str(k): v for k, v in persona_meta.items()},
        'calls': plan,
    }, f, indent=1)

df.to_csv(os.path.join(OUT_DIR, 'psi_features_with_personas_k25.csv'), index=False)
print(f"\nSaved experiment_plan.json ({len(plan)} calls)")
