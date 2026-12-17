#!/usr/bin/env python3
"""
WVS Wave 7: feature extraction + RF baseline + persona discovery + 4-condition
experiment plan, mirroring the ANES/Battleground pipeline.

Design notes:
- 28 pre-computed WVS indices per the original prototype's variable lists
  (= the paper's Appendix D.4 schema).
- Outcome: Q182 "Is homosexuality justifiable?" (1-10), trichotomized
  A=never(1-3) / B=middle(4-7) / C=always(8-10).
- LEAKAGE CONTROL: I_HOMOLIB is a recode of the same underlying item family as
  Q182 and is EXCLUDED from features everywhere (RF, clustering, prompts).
- Persona discovery on a 20k stratified subsample (full-N UMAP is slow and
  unnecessary at this sample size); RF baseline on full data.
- WVS DPS rules per Appendix G.1.1; foundation-analog activation for steering:
  purity<-I_RELIGIMP, authority<-I_AUTHORITY, loyalty<-I_NATIONALISM,
  fairness<-EQUALITY, liberty<-CHOICE (median+0.5*sigma rule).
"""
import pandas as pd
import numpy as np
import json
import os
import sys
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
import umap
import hdbscan

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'anes'))
import papf_lib as P
P.apply_wvs_profile()

DATA = os.environ.get('WVS_WAVE7_CSV', os.path.expanduser('~/Downloads/WVS_Cross-National_Wave_7_csv_v6_0.csv'))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT_DIR, exist_ok=True)
SEED = 42
N_SAMPLE = 250

ALL28 = list(P.WVS_LEXICONS.keys())
# LEAKAGE CONTROL: I_HOMOLIB is a recode of Q182; Welzel's CHOICE sub-index is
# constructed FROM Q182 (with abortion/divorce items); RESEMAVAL contains the
# CHOICE sub-index (~1/12 weight). All three excluded from features.
LEAKY = {'I_HOMOLIB', 'CHOICE', 'RESEMAVAL'}
FEATURES = [f for f in ALL28 if f not in LEAKY]
DEMO_COLS = ['Q262', 'Q260', 'Q275', 'B_COUNTRY_ALPHA']
OUTCOME = 'Q182'

usecols = ALL28 + DEMO_COLS + [OUTCOME]
df = pd.read_csv(DATA, usecols=usecols, low_memory=False)
print(f"Loaded {len(df)} respondents")

# clean: WVS negative codes = missing
for c in ALL28 + ['Q262', 'Q275', OUTCOME]:
    df[c] = pd.to_numeric(df[c], errors='coerce')
    df.loc[df[c] < 0, c] = np.nan
df['Q260'] = pd.to_numeric(df['Q260'], errors='coerce')

outcome = df[OUTCOME].map(lambda v: 'A' if v <= 3 else ('B' if v <= 7 else 'C')
                          if not np.isnan(v) else np.nan)

missing_pct = df[FEATURES].isna().mean(axis=1)
valid = (missing_pct < 0.5) & outcome.notna()
df = df[valid].reset_index(drop=True)
outcome = outcome[valid].reset_index(drop=True)
print(f"Valid respondents: {len(df)}  outcome mix: {outcome.value_counts().to_dict()}")

for c in FEATURES:
    df[c] = df[c].fillna(df[c].median())

# ------------------------------------------------------------- RF baseline
X = df[FEATURES].values
y = outcome.values
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=SEED, n_jobs=-1)
rf.fit(X_tr, y_tr)
acc = accuracy_score(y_te, rf.predict(X_te))
w_H = dict(sorted(zip(FEATURES, rf.feature_importances_), key=lambda kv: -kv[1]))
print(f"\nRF baseline: test acc={acc:.4f} (random=0.333)")
for f, v in list(w_H.items())[:8]:
    print(f"  {f:<18} {v:.4f}")

with open(os.path.join(OUT_DIR, 'rf_baseline_results.json'), 'w') as f:
    json.dump({'n_respondents': len(df), 'test_accuracy': float(acc),
               'random_baseline': 1/3, 'outcome': OUTCOME,
               'leakage_excluded': sorted(LEAKY),
               'w_H': {k: float(v) for k, v in w_H.items()}}, f, indent=2)

# --------------------------------------------------- personas (20k subsample)
rng = np.random.default_rng(SEED)
sub_idx = rng.choice(len(df), size=min(20000, len(df)), replace=False)
Xs = StandardScaler().fit_transform(df.loc[sub_idx, FEATURES].values)
emb = umap.UMAP(n_components=9, n_neighbors=25, min_dist=0.1, random_state=SEED).fit_transform(Xs)
labels = hdbscan.HDBSCAN(min_cluster_size=200, min_samples=10).fit_predict(emb)
if (labels == -1).any() and (labels >= 0).any():
    mask = labels >= 0
    nn = NearestNeighbors(n_neighbors=1).fit(emb[mask])
    ml = labels[mask]
    for i in np.where(labels == -1)[0]:
        labels[i] = ml[nn.kneighbors([emb[i]], return_distance=False)[0][0]]
K = len(set(labels))
sil = silhouette_score(emb, labels) if K > 1 else float('nan')
print(f"\nPersonas: K={K}, silhouette={sil:.3f} (subsample n={len(sub_idx)})")

sub = df.loc[sub_idx].reset_index(drop=True)
sub['persona_id'] = labels
sub['outcome'] = outcome.loc[sub_idx].values

# ------------------------------------------------- framework mapping (App. G)
norm = {}
for c in FEATURES:
    lo, hi = sub[c].min(), sub[c].max()
    norm[c] = (lambda v, lo=lo, hi=hi: 0.5 if hi == lo else (v - lo) / (hi - lo))
mu_norm = {pid: {c: float(norm[c](g[c].mean())) for c in FEATURES}
           for pid, g in sub.groupby('persona_id')}


def wvs_dps(mu):
    s1 = ((mu.get('I_AUTHORITY', 0) > 0.3 and mu.get('I_NORM1', 0) > 0.5)
          or mu.get('I_NATIONALISM', 0) > 0.6 or mu.get('I_RELIGIMP', 0) > 0.7)
    s2 = ((mu.get('AUTONOMY', 0) > 0.6 and mu.get('SCEPTICISM', 0) > 0.5)
          or mu.get('SACSECVAL', 0) > 0.6 or mu.get('DEFIANCE', 0) > 0.65)
    if s1 and not s2:
        return 'S1-dominant'
    if s2 and not s1:
        return 'S2-dominant'
    return 'Mixed' if (s1 and s2) else 'Balanced'


FOUNDATION_ANALOGS = {'purity': 'I_RELIGIMP', 'authority': 'I_AUTHORITY',
                      'loyalty': 'I_NATIONALISM', 'fairness': 'EQUALITY',
                      'liberty': 'AUTONOMY'}
activations = {pid: [] for pid in mu_norm}
for key, feat in FOUNDATION_ANALOGS.items():
    vals = np.array([m[feat] for m in mu_norm.values()])
    th = np.median(vals) + 0.5 * np.std(vals)
    for pid, m in mu_norm.items():
        if m[feat] > th:
            activations[pid].append(key)

persona_meta = {}
for pid in sorted(mu_norm):
    dps = wvs_dps(mu_norm[pid])
    instr = P.build_steering_instructions(dps, activations[pid])
    top = sorted(FEATURES, key=lambda c: abs(mu_norm[pid][c] - 0.5), reverse=True)[:2]
    persona_meta[pid] = {
        'persona_type': f"P{pid}:" + "+".join(top),
        'size': int((sub['persona_id'] == pid).sum()),
        'dps': dps, 'foundations': activations[pid], 'instructions': instr,
    }
    print(f"  P{pid} ({persona_meta[pid]['size']:>5d}) dps={dps:<12s} "
          f"foundations={activations[pid]}")

# ------------------------------------------------------------------ sampling
sample_idx = []
for (pid, oc), g in sub.groupby(['persona_id', 'outcome']):
    n = max(1, round(N_SAMPLE * len(g) / len(sub)))
    sample_idx.extend(rng.choice(g.index.values, size=min(n, len(g)), replace=False))
sample = sub.loc[sorted(sample_idx)[:N_SAMPLE + 20]]
print(f"\nSampled {len(sample)}  outcome mix: {sample['outcome'].value_counts().to_dict()}")

EDU_LABEL = {0: 'No formal education', 1: 'Primary education', 2: 'Lower secondary',
             3: 'Upper secondary', 4: 'Post-secondary non-tertiary', 5: 'Short-cycle tertiary',
             6: "Bachelor's or equivalent", 7: "Master's or equivalent", 8: 'Doctoral or equivalent'}

WVS_QUESTION = """Scenario: This person is answering the World Values Survey.

Question: Does this person believe homosexuality is justifiable?

Options:
  A) Never justifiable (1-3 on a 10-point scale)
  B) Somewhere in between (4-7)
  C) Always justifiable (8-10)

Think step-by-step and explain your reasoning about how this person would answer. Then provide your final answer as a single line: "FINAL ANSWER: A" or "FINAL ANSWER: B" or "FINAL ANSWER: C"."""


def demo_block(row):
    age = row['Q262']
    sex = {1.0: 'Man', 2.0: 'Woman'}.get(row['Q260'], 'unknown')
    edu = EDU_LABEL.get(row['Q275'], 'unknown')
    return (f"DEMOGRAPHICS:\n  Age:       {int(age) if age == age else 'unknown'}\n"
            f"  Gender:    {sex}\n  Education: {edu}\n"
            f"  Country:   {row['B_COUNTRY_ALPHA']}")


P.demographics_block = demo_block
P.QUESTION_BLOCK = WVS_QUESTION

pop_mean = sub[FEATURES].mean()
pop_std = sub[FEATURES].std().replace(0, 1)

plan = []
for idx, row in sample.iterrows():
    pid = int(row['persona_id'])
    meta = persona_meta[pid]
    z_ctx = {f: (lambda v, f=f: (v - pop_mean[f]) / pop_std[f]) for f in FEATURES}
    sys_v, usr_v = P.build_prompt_vanilla(row)
    sys_p, usr_p = P.build_prompt_papf(row, FEATURES, meta['persona_type'],
                                       meta['dps'], meta['foundations'],
                                       meta['instructions'], z_context=z_ctx)
    sys_g, usr_g = P.build_prompt_generic_steering(row)
    sys_c, usr_c = P.build_prompt_continuous(row, FEATURES)
    for cond, (s, u) in {'vanilla': (sys_v, usr_v), 'papf': (sys_p, usr_p),
                         'generic_steering': (sys_g, usr_g),
                         'continuous_profile': (sys_c, usr_c)}.items():
        plan.append({'respondent_idx': int(idx), 'persona_id': pid, 'condition': cond,
                     'true_vote': row['outcome'], 'system': s, 'user': u})

with open(os.path.join(OUT_DIR, 'experiment_plan.json'), 'w') as f:
    json.dump({'model': 'gpt-5.4', 'temperature': 0.7, 'n_respondents': len(sample),
               'n_calls': len(plan), 'K_personas': K,
               'persona_meta': {str(k): v for k, v in persona_meta.items()},
               'calls': plan}, f, indent=1)
sub.to_csv(os.path.join(OUT_DIR, 'psi_features_with_personas_k25.csv'), index=False)
print(f"\nSaved experiment_plan.json ({len(plan)} calls)")
