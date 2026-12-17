#!/usr/bin/env python3
"""
Cross-model synthesis (E1 + E1b) and the PAS-vs-accuracy dissociation test.

Five model families, identical prompts, identical 252 ANES respondents.
Two questions:
  1. Does conditioning improve expressed-reasoning alignment everywhere?
  2. Do PAS and accuracy agree on *which* conditioning is best?

(2) is the validity question. PAS rewards a response for emphasizing the
features that predict human decisions; accuracy rewards getting the decision
right. If a condition carrying zero individual information (generic steering)
can top the PAS ranking while bottoming the accuracy ranking, then PAS is
gameable by vocabulary alone -- a Goodhart failure of the metric, and a direct
argument for the intervention-based metrics (DIS_causal, LDD) this paper adds.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'anes')
MODELS = [
    ('', 'GPT-5.4 (OpenAI)'),
    ('_deepseek_v4p1', 'DeepSeek-v4.1 (Fireworks)'),
    ('_qwen4_max', 'Qwen4-max (Fireworks)'),
    ('_kimi_k3', 'Kimi-k3 (Fireworks)'),
    ('_glm_5p3', 'GLM-5.3 (Fireworks)'),
]
CONDS = ['vanilla', 'generic_steering', 'papf', 'continuous_profile']

frames = {}
for tag, label in MODELS:
    path = os.path.join(BASE, f'experiment_metrics{tag}.csv')
    if os.path.exists(path):
        frames[label] = pd.read_csv(path)

# ----------------------------------------------------------- 1. dPAS table
print("=" * 100)
print("CROSS-MODEL: PAS gain over vanilla (paired, same 252 ANES respondents)")
print("=" * 100)
print(f"{'Model':<28}{'generic':>14}{'PAPF':>14}{'continuous':>14}{'   best by PAS':>18}")
print("-" * 100)
rows = {}
for label, df in frames.items():
    van = df[df.condition == 'vanilla'].set_index('respondent_idx')['pas']
    cell, deltas = {}, {}
    for c in ['generic_steering', 'papf', 'continuous_profile']:
        g = df[df.condition == c].set_index('respondent_idx')['pas']
        common = van.index.intersection(g.index)
        d = (g.loc[common] - van.loc[common])
        t, p = stats.ttest_1samp(d, 0)
        deltas[c] = d.mean()
        cell[c] = f"{d.mean():+.3f} (d={d.mean()/d.std(ddof=1):.2f})"
    best = max(deltas, key=deltas.get)
    rows[label] = deltas
    print(f"{label:<28}{cell['generic_steering']:>14}{cell['papf']:>14}"
          f"{cell['continuous_profile']:>14}{best:>18}")

# ------------------------------------------- 2. PAS vs accuracy dissociation
print("\n" + "=" * 100)
print("VALIDITY TEST: does the PAS ranking agree with the accuracy ranking?")
print("=" * 100)
print(f"{'Model':<28}{'PAS-best':>20}{'Acc-best':>20}{'generic PAS rank':>18}{'generic Acc rank':>18}")
print("-" * 100)
disagree = 0
summary = {}
for label, df in frames.items():
    pas = {c: df[df.condition == c]['pas'].mean() for c in CONDS}
    acc = {c: df[df.condition == c]['correct'].astype(float).mean() for c in CONDS}
    cond3 = ['generic_steering', 'papf', 'continuous_profile']
    pas_best = max(cond3, key=lambda c: pas[c])
    acc_best = max(cond3, key=lambda c: acc[c])
    pas_rank = sorted(cond3, key=lambda c: -pas[c]).index('generic_steering') + 1
    acc_rank = sorted(cond3, key=lambda c: -acc[c]).index('generic_steering') + 1
    if pas_best != acc_best:
        disagree += 1
    summary[label] = {'pas': pas, 'acc': acc, 'pas_best': pas_best, 'acc_best': acc_best}
    print(f"{label:<28}{pas_best:>20}{acc_best:>20}{pas_rank:>18}{acc_rank:>18}")

print(f"\nPAS-best != Accuracy-best in {disagree}/{len(frames)} models.")

# Spearman correlation between the two rankings, pooled over model x condition
pairs = [(summary[m]['pas'][c], summary[m]['acc'][c])
         for m in summary for c in ['generic_steering', 'papf', 'continuous_profile']]
rho, p = stats.spearmanr([x for x, _ in pairs], [y for _, y in pairs])
print(f"Spearman(PAS, accuracy) across all model x condition cells: "
      f"rho={rho:+.3f} (p={p:.3f}, n={len(pairs)})")

# Generic steering gets the SAME demographics block as vanilla plus a fixed
# block of psychological/moral vocabulary that is byte-identical for every
# respondent: it adds no individual *psychological* information and cannot
# individuate. Does it still beat the individually-informed conditions on PAS
# while losing on accuracy?
print("\nGeneric steering adds NO individual psychological information")
print("(same steering text for all 252 respondents). Where does it land?")
print(f"{'Model':<28}{'PAS vs PAPF':>16}{'Acc vs PAPF':>16}{'verdict':>34}")
print("-" * 100)
for label, s in summary.items():
    dp = s['pas']['generic_steering'] - s['pas']['papf']
    da = s['acc']['generic_steering'] - s['acc']['papf']
    if dp > 0 and da < 0:
        v = "PAS says better, accuracy says worse"
    elif dp < 0 and da < 0:
        v = "both say worse (PAS behaves)"
    else:
        v = "mixed"
    print(f"{label:<28}{dp:>+16.3f}{da:>+16.3f}{v:>34}")
