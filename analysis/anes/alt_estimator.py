#!/usr/bin/env python3
"""
YhUN ask: does PAS depend on using Random Forest Gini importance as the human
baseline? Re-estimate w_H with L1-regularized logistic regression (|coef|
averaged over classes, l1-normalized) and re-score all cached LLM responses
under both estimators. Run per dataset with --dir.
"""
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import papf_lib as P

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
if '--dir' in sys.argv:
    OUT_DIR = sys.argv[sys.argv.index('--dir') + 1]

df = pd.read_csv(os.path.join(OUT_DIR, 'psi_features.csv'))
drop = {'vote_choice', 'INTERNAL_ID'}
feature_cols = [c for c in df.columns if c not in drop and not c.startswith('demo_')]

X = StandardScaler().fit_transform(df[feature_cols].values)
y = df['vote_choice'].values

logit = LogisticRegression(penalty='l1', solver='saga', C=0.5, max_iter=5000)
logit.fit(X, y)
coefs = np.mean(np.abs(logit.coef_), axis=0)
w_H_logit = dict(zip(feature_cols, coefs / coefs.sum()))

with open(os.path.join(OUT_DIR, 'rf_baseline_results.json')) as f:
    w_H_rf = json.load(f)['w_H']
FEATURES = list(w_H_rf.keys())

rho, rho_p = stats.spearmanr([w_H_rf[f] for f in FEATURES],
                             [w_H_logit.get(f, 0) for f in FEATURES])
print(f"{os.path.basename(OUT_DIR)}: Spearman rho between RF-Gini and L1-logistic w_H: "
      f"{rho:.3f} (p={rho_p:.4f})")
print(f"\n{'Feature':<28} {'RF-Gini':>9} {'L1-logit':>9}")
for f in sorted(FEATURES, key=lambda f: -w_H_rf[f]):
    print(f"{f:<28} {w_H_rf[f]:>9.4f} {w_H_logit.get(f, 0):>9.4f}")

recs = []
with open(os.path.join(OUT_DIR, 'responses.jsonl')) as f:
    for line in f:
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            pass

rows = []
for r in recs:
    w_llm = P.extract_llm_weights(r['response'], FEATURES)
    rows.append({'respondent_idx': r['respondent_idx'], 'condition': r['condition'],
                 'pas_rf': P.pas(w_H_rf, w_llm, FEATURES),
                 'pas_logit': P.pas(w_H_logit, w_llm, FEATURES)})
mdf = pd.DataFrame(rows).drop_duplicates(subset=['respondent_idx', 'condition'])

print(f"\n{'Condition':<22} {'PAS(RF)':>9} {'PAS(logit)':>11}")
out = {}
for cond, g in mdf.groupby('condition'):
    out[cond] = {'pas_rf': float(g['pas_rf'].mean()), 'pas_logit': float(g['pas_logit'].mean())}
    print(f"{cond:<22} {g['pas_rf'].mean():>9.3f} {g['pas_logit'].mean():>11.3f}")

tests = {}
van = mdf[mdf.condition == 'vanilla'].set_index('respondent_idx')
print(f"\nPaired dPAS vs vanilla under BOTH estimators:")
print(f"{'Condition':<22} {'dPAS(RF)':>10} {'p(RF)':>10} {'dPAS(logit)':>12} {'p(logit)':>10}")
for cond in ['papf', 'generic_steering', 'continuous_profile']:
    g = mdf[mdf.condition == cond].set_index('respondent_idx')
    common = van.index.intersection(g.index)
    d_rf = (g.loc[common, 'pas_rf'] - van.loc[common, 'pas_rf']).values
    d_lg = (g.loc[common, 'pas_logit'] - van.loc[common, 'pas_logit']).values
    _, p_rf = stats.ttest_1samp(d_rf, 0)
    _, p_lg = stats.ttest_1samp(d_lg, 0)
    tests[cond] = {'dpas_rf': float(d_rf.mean()), 'p_rf': float(p_rf),
                   'dpas_logit': float(d_lg.mean()), 'p_logit': float(p_lg)}
    print(f"{cond:<22} {d_rf.mean():>+10.3f} {p_rf:>10.2e} {d_lg.mean():>+12.3f} {p_lg:>10.2e}")

with open(os.path.join(OUT_DIR, 'alt_estimator_results.json'), 'w') as f:
    json.dump({'spearman_rho_wH': float(rho), 'spearman_p': float(rho_p),
               'w_H_logit': {k: float(v) for k, v in w_H_logit.items()},
               'condition_means': out, 'paired_tests': tests}, f, indent=2)
print("\nSaved alt_estimator_results.json")
