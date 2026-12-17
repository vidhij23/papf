#!/usr/bin/env python3
"""
E3 — fidelity vs. bits of individuating information.

Pools the frontier arms with the cached base-experiment arms (same 252 ANES
respondents, so every point is paired) and plots-as-text PAS and accuracy
against the information capacity of each prompt.

Also answers two questions the curve raises:
  * does the PAS ranking track the information ordering, or the vocabulary?
  * how much of the previously-reported conditioned effect was the
    emotional_reactivity display bug? (continuous_norm vs continuous_profile)
"""
import json
import os
import numpy as np
import pandas as pd
from scipy import stats

ANES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'anes')

base = pd.read_csv(os.path.join(ANES, 'experiment_metrics.csv'))
front = pd.read_csv(os.path.join(ANES, 'frontier', 'experiment_metrics.csv'))
df = pd.concat([base, front], ignore_index=True)
df['correct'] = df['correct'].astype(float)

with open(os.path.join(ANES, 'frontier', 'experiment_plan.json')) as f:
    bits = json.load(f)['information_capacity_bits']

ORDER = ['vanilla', 'generic_steering', 'party_only', 'persona_label', 'top1',
         'top3', 'top5', 'continuous_norm', 'continuous_profile', 'papf']
LABEL = {
    'vanilla': 'vanilla (demographics only)',
    'generic_steering': 'generic steering (no individuation)',
    'party_only': 'party-ID bucket',
    'persona_label': 'persona label only',
    'top1': 'top-1 feature',
    'top3': 'top-3 features',
    'top5': 'top-5 features',
    'continuous_norm': 'full profile (normalized display)',
    'continuous_profile': 'full profile (original display)',
    'papf': 'PAPF (persona + steering + top-5)',
}

van = df[df.condition == 'vanilla'].set_index('respondent_idx')

print("=" * 104)
print("INFORMATION-ALIGNMENT FRONTIER  (ANES, GPT-5.4, n=252 paired respondents)")
print("=" * 104)
print(f"{'arm':<38}{'bits':>7}{'PAS':>9}{'dPAS':>9}{'p':>11}{'accuracy':>11}{'dAcc':>9}")
print("-" * 104)

rows = []
for c in ORDER:
    g = df[df.condition == c]
    if g.empty:
        continue
    gi = g.set_index('respondent_idx')
    common = van.index.intersection(gi.index)
    dpas = (gi.loc[common, 'pas'] - van.loc[common, 'pas'])
    dacc = (gi.loc[common, 'correct'] - van.loc[common, 'correct'])
    if c == 'vanilla':
        pstr, dp, da = '—', 0.0, 0.0
    else:
        t, p = stats.ttest_1samp(dpas, 0)
        pstr, dp, da = f"{p:.1e}", dpas.mean(), dacc.mean()
    b = bits.get(c, bits.get('continuous_profile') if c == 'papf' else np.nan)
    rows.append({'arm': c, 'bits': b, 'pas': g['pas'].mean(),
                 'dpas': dp, 'acc': g['correct'].mean(), 'dacc': da})
    print(f"{LABEL[c]:<38}{b:>7.2f}{g['pas'].mean():>9.3f}{dp:>+9.3f}{pstr:>11}"
          f"{g['correct'].mean():>11.3f}{da:>+9.3f}")

R = pd.DataFrame(rows)

# ---------------------------------------------- does fidelity track bits?
print("\n" + "=" * 104)
print("DOES FIDELITY TRACK INFORMATION?  (Spearman across arms)")
print("=" * 104)
sub = R[R.arm != 'papf']          # papf adds steering text, not just information
for metric in ['pas', 'acc']:
    rho, p = stats.spearmanr(sub['bits'], sub[metric])
    print(f"  bits vs {metric:<4}: rho={rho:+.3f}  (p={p:.3f}, n={len(sub)})")

# ------------------------------------- the zero-information arms vs the curve
print("\n" + "=" * 104)
print("WHERE DO THE ZERO-INFORMATION ARMS SIT?")
print("=" * 104)
gen = R[R.arm == 'generic_steering'].iloc[0]
for c in ['party_only', 'persona_label', 'top1', 'top3']:
    r = R[R.arm == c].iloc[0]
    print(f"  generic steering (0 bits) vs {LABEL[c]:<24} ({r['bits']:.2f} bits): "
          f"PAS {gen['pas']:.3f} vs {r['pas']:.3f}   "
          f"accuracy {gen['acc']:.3f} vs {r['acc']:.3f}")

# ------------------------------------------------ display-bug magnitude
print("\n" + "=" * 104)
print("DISPLAY-BUG CONTROL: normalized vs original full-profile rendering")
print("=" * 104)
a = df[df.condition == 'continuous_norm'].set_index('respondent_idx')
b = df[df.condition == 'continuous_profile'].set_index('respondent_idx')
common = a.index.intersection(b.index)
for metric, name in [('pas', 'PAS'), ('correct', 'accuracy')]:
    d = (a.loc[common, metric] - b.loc[common, metric]).dropna()
    t, p = stats.ttest_1samp(d, 0)
    print(f"  {name:<9} normalized − original = {d.mean():+.3f}  (t={t:+.2f}, p={p:.3f}, n={len(d)})")
print("  -> a null here means the off-scale emotional_reactivity rendering did not")
print("     materially affect previously reported conditioned results.")

R.to_csv(os.path.join(ANES, 'frontier', 'frontier_curve.csv'), index=False)
print("\nSaved frontier/frontier_curve.csv")
