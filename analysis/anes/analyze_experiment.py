#!/usr/bin/env python3
"""
Analyze the ANES experiment.

Per condition (vanilla / papf / generic_steering / continuous_profile):
- PAS: cosine(w_H, w_LLM_i) per respondent (w_H from rf_baseline_results.json)
- DPB / DIS per Appendix C / E classifications
- Outcome accuracy
- Paired t-tests of each condition vs vanilla on per-respondent PAS
  (only respondents present in both conditions), with Bonferroni correction
  across the 3 comparisons; Cohen's d from paired differences.
- ty7o check: completion-token length by condition and by DPB tercile
  (does "System 2"-scored text actually run longer?)
"""
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import papf_lib as P

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
if '--dir' in sys.argv:
    OUT_DIR = sys.argv[sys.argv.index('--dir') + 1]
WVS_MODE = '--wvs' in sys.argv
if WVS_MODE:
    P.apply_wvs_profile()
# --tag <name>: analyze responses_<tag>.jsonl and write *_<tag> outputs (cross-model runs)
TAG = sys.argv[sys.argv.index('--tag') + 1] if '--tag' in sys.argv else None
RESP_FILE = f'responses_{TAG}.jsonl' if TAG else 'responses.jsonl'
SUFFIX = f'_{TAG}' if TAG else ''

with open(os.path.join(OUT_DIR, 'rf_baseline_results.json')) as f:
    w_H = json.load(f)['w_H']
FEATURES = list(w_H.keys())

recs = []
with open(os.path.join(OUT_DIR, RESP_FILE)) as f:
    for line in f:
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            pass
print(f"Loaded {len(recs)} responses")

rows = []
for r in recs:
    w_llm = P.extract_llm_weights(r['response'], FEATURES)
    pred = P.parse_final_letter(r['response']) if WVS_MODE else P.parse_final_answer(r['response'])
    rows.append({
        'respondent_idx': r['respondent_idx'],
        'persona_id': r['persona_id'],
        'condition': r['condition'],
        'true_vote': r['true_vote'],
        'pred_vote': pred,
        'correct': (pred == r['true_vote']) if pred else np.nan,
        'pas': P.pas(w_H, w_llm, FEATURES),
        'dpb': P.dpb(w_llm, available=FEATURES),
        'dis': P.dis(w_llm, available=FEATURES),
        'tokens': r['completion_tokens'],
    })
df = pd.DataFrame(rows)
df = df.drop_duplicates(subset=['respondent_idx', 'condition'], keep='first')
df.to_csv(os.path.join(OUT_DIR, f'experiment_metrics{SUFFIX}.csv'), index=False)

# ------------------------------------------------------------- summary table
print("\n" + "=" * 86)
print(f"{'Condition':<22} {'N':>4} {'PAS':>8} {'DPB':>8} {'DIS':>8} {'Acc':>8} {'Tokens':>8}")
print("-" * 86)
summary = {}
for cond, g in df.groupby('condition'):
    summary[cond] = {
        'n': len(g), 'pas': g['pas'].mean(), 'dpb': g['dpb'].mean(),
        'dis': g['dis'].mean(), 'acc': g['correct'].mean(),
        'tokens': g['tokens'].mean(),
    }
    s = summary[cond]
    print(f"{cond:<22} {s['n']:>4d} {s['pas']:>8.3f} {s['dpb']:>8.3f} "
          f"{s['dis']:>8.3f} {s['acc']:>8.3f} {s['tokens']:>8.0f}")

# --------------------------------------------------- paired tests vs vanilla
print("\nPaired comparisons vs vanilla (per-respondent PAS deltas):")
print(f"{'Condition':<22} {'N-pair':>6} {'dPAS':>8} {'t':>7} {'p(raw)':>10} "
      f"{'p(Bonf x3)':>11} {'Cohen d':>8}")
print("-" * 86)
van = df[df['condition'] == 'vanilla'].set_index('respondent_idx')
tests = {}
for cond in ['papf', 'generic_steering', 'continuous_profile']:
    g = df[df['condition'] == cond].set_index('respondent_idx')
    common = van.index.intersection(g.index)
    d = (g.loc[common, 'pas'] - van.loc[common, 'pas']).values
    t, p = stats.ttest_1samp(d, 0)
    p_bonf = min(p * 3, 1.0)
    cohen = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan
    tests[cond] = {'n': len(common), 'dpas': float(d.mean()), 't': float(t),
                   'p_raw': float(p), 'p_bonf': float(p_bonf), 'cohen_d': float(cohen)}
    print(f"{cond:<22} {len(common):>6d} {d.mean():>+8.3f} {t:>7.2f} "
          f"{p:>10.2e} {p_bonf:>11.2e} {cohen:>8.2f}")

# ------------------------------------------------- ty7o: DPB vs length check
print("\nty7o check — completion tokens by DPB tercile (within each condition):")
for cond, g in df.groupby('condition'):
    g = g.dropna(subset=['dpb'])
    if len(g) < 9:
        continue
    try:
        terc = pd.qcut(g['dpb'], 3, labels=['lowDPB(S1-ish)', 'mid', 'highDPB(S2-ish)'], duplicates='drop')
    except ValueError:
        terc = pd.qcut(g['dpb'], 3, duplicates='drop')  # too many ties for named terciles
    means = g.groupby(terc, observed=True)['tokens'].mean()
    r_corr, p_corr = stats.pearsonr(g['dpb'], g['tokens'])
    print(f"  {cond:<22} " +
          "  ".join(f"{k}={v:.0f}" for k, v in means.items()) +
          f"  | pearson r={r_corr:+.3f} (p={p_corr:.3f})")

with open(os.path.join(OUT_DIR, f'experiment_results{SUFFIX}.json'), 'w') as f:
    json.dump({'summary': {k: {kk: (None if pd.isna(vv) else float(vv)) for kk, vv in v.items()}
                           for k, v in summary.items()},
               'paired_tests_vs_vanilla': tests}, f, indent=2)
print(f"\nSaved experiment_metrics{SUFFIX}.csv, experiment_results{SUFFIX}.json")
