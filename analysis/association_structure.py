#!/usr/bin/env python3
"""
ASF — Association-Structure Fidelity: a behavioural analogue of PAS.

Why
---
PAS compares the human feature-importance profile w_H against feature weights
extracted from the model's *text*. That is what makes it gameable: a prompt that
says "consider moral values such as care, fairness, loyalty" plants the
vocabulary the extractor scores, so `generic_steering` - which carries zero
individuating information - tops PAS on 3 of 5 model families while placing last
on accuracy in 5 of 5.

ASF asks the same question of the *predictions* instead of the prose:

    does each psychological feature relate to the model's predicted vote the way
    it relates to the real vote?

Human vector   a_H[j] = assoc(feature_j, true_vote)
Model vector   a_M[j] = assoc(feature_j, predicted_vote)
    ASF = cosine(a_H, a_M)

Because a_M is computed from choices, not words, no amount of planted vocabulary
can move it. A condition can only score well by actually reproducing the human
association structure. This is the behavioural control PAS lacks, and it is
cheap: it runs entirely on predictions already cached.

Association measure: point-biserial (Pearson between a standardised feature and
a binary outcome) on the two major classes, dropping third-party/"Other" so the
outcome is well-defined. Reported alongside Spearman rank agreement and the
per-feature breakdown.

Also reported
-------------
* Degenerate-prediction guard: a condition that predicts one class for everybody
  has zero variance in the outcome, so every association is undefined. Those are
  flagged rather than silently scored - that is exactly the Battleground
  `generic_steering` case (modal share 1.00, entropy 0.00).
* Party-variance share: the fraction of prediction variance explained by
  political identity alone. Recent work (arXiv 2611.29805) finds LLM simulations
  let party identification explain 2.5-7.6x as much response variance as in human
  samples; this is the comparable statistic on our data.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASETS = {
    'anes': ('Harris', 'Trump'),
    'battleground': ('Harris', 'Trump'),
    'wvs': ('A', 'B'),
}
PARTY_FEATURE = 'political_identity_strength'


def assoc_vector(feat_df, idx, outcome, feats, pos, neg):
    """Point-biserial association of each feature with a binary outcome."""
    keep = [i for i, o in zip(idx, outcome) if o in (pos, neg)]
    y = np.array([1.0 if o == pos else 0.0
                  for o in outcome if o in (pos, neg)])
    if len(y) < 20 or y.std() == 0:
        return None, len(y), (y.std() == 0)
    X = feat_df.loc[keep, feats].to_numpy(dtype=float)
    a = np.zeros(len(feats))
    for j in range(len(feats)):
        col = X[:, j]
        if col.std() == 0:
            a[j] = 0.0
        else:
            a[j] = np.corrcoef(col, y)[0, 1]
    return a, len(y), False


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else float('nan')


def main():
    summary = {}
    for ds, (pos, neg) in DATASETS.items():
        mpath = os.path.join(ROOT, ds, 'experiment_metrics.csv')
        fpath = os.path.join(ROOT, ds, 'psi_features_with_personas_k25.csv')
        if not (os.path.exists(mpath) and os.path.exists(fpath)):
            continue
        m = pd.read_csv(mpath)
        fdf = pd.read_csv(fpath)
        with open(os.path.join(ROOT, ds, 'rf_baseline_results.json')) as f:
            w_H = json.load(f)['w_H']
        feats = [c for c in sorted(w_H) if c in fdf.columns]

        # human reference: real votes of the same respondents that were simulated
        rid = sorted(m['respondent_idx'].unique())
        # outcome column differs by dataset: political sets use vote_choice,
        # WVS stores the recoded 3-class label in `outcome`.
        ocol = 'vote_choice' if 'vote_choice' in fdf.columns else 'outcome'
        truth = fdf.loc[rid, ocol].astype(str).tolist()
        a_H, n_H, _ = assoc_vector(fdf, rid, truth, feats, pos, neg)
        if a_H is None:
            print(f"{ds}: no usable human reference"); continue

        print("=" * 98)
        print(f"{ds.upper()}  ({len(feats)} features, human reference n={n_H}, "
              f"{pos} vs {neg})")
        print("=" * 98)
        print(f"  {'condition':<22}{'ASF':>8}{'Spearman':>11}{'n':>7}"
              f"{'modal share':>13}{'party var share':>17}")
        print("  " + "-" * 78)

        rows = {}
        for c, g in m.groupby('condition'):
            g = g.sort_values('respondent_idx')
            ids = g['respondent_idx'].tolist()
            preds = g['pred_vote'].astype(str).tolist()
            modal = max(pd.Series(preds).value_counts()) / len(preds)

            a_M, n_M, degenerate = assoc_vector(fdf, ids, preds, feats, pos, neg)
            if a_M is None:
                note = "DEGENERATE (one class only)" if degenerate else f"n={n_M} too small"
                print(f"  {c:<22}{'—':>8}{'—':>11}{n_M:>7}{modal:>13.2f}"
                      f"{'  ' + note:>17}")
                rows[c] = {'asf': None, 'n': n_M, 'modal_share': float(modal),
                           'degenerate': bool(degenerate)}
                continue

            asf = cos(a_H, a_M)
            rho, _ = stats.spearmanr(a_H, a_M)

            # party-variance share of the predicted outcome
            if PARTY_FEATURE in fdf.columns:
                keep = [i for i, o in zip(ids, preds) if o in (pos, neg)]
                y = np.array([1.0 if o == pos else 0.0 for o in preds if o in (pos, neg)])
                p = fdf.loc[keep, PARTY_FEATURE].to_numpy(dtype=float)
                pv = float(np.corrcoef(p, y)[0, 1] ** 2) if p.std() and y.std() else float('nan')
            else:
                pv = float('nan')

            print(f"  {c:<22}{asf:>8.3f}{rho:>+11.3f}{n_M:>7}{modal:>13.2f}{pv:>17.3f}")
            rows[c] = {'asf': asf, 'spearman': float(rho), 'n': n_M,
                       'modal_share': float(modal), 'party_var_share': pv,
                       'degenerate': False}

        # human party-variance share for comparison
        keep = [i for i, o in zip(rid, truth) if o in (pos, neg)]
        yh = np.array([1.0 if o == pos else 0.0 for o in truth if o in (pos, neg)])
        if PARTY_FEATURE in fdf.columns:
            ph = fdf.loc[keep, PARTY_FEATURE].to_numpy(dtype=float)
            pvh = float(np.corrcoef(ph, yh)[0, 1] ** 2) if ph.std() and yh.std() else float('nan')
        else:
            pvh = float('nan')
        print(f"  {'[real respondents]':<22}{1.000:>8.3f}{1.000:>+11.3f}{n_H:>7}"
              f"{max(pd.Series(truth).value_counts())/len(truth):>13.2f}{pvh:>17.3f}")
        summary[ds] = {'features': feats, 'human_party_var_share': pvh,
                       'conditions': rows}
        print()

    # ---------------- does ASF agree with PAS, or with accuracy? -----------
    print("=" * 98)
    print("DOES THE BEHAVIOURAL METRIC RANK ARMS LIKE PAS, OR LIKE ACCURACY?")
    print("=" * 98)
    print(f"{'dataset':<16}{'condition':<22}{'PAS':>8}{'ASF':>8}{'accuracy':>11}")
    print("-" * 98)
    for ds in summary:
        m = pd.read_csv(os.path.join(ROOT, ds, 'experiment_metrics.csv'))
        m['correct'] = m['correct'].astype(float)
        agg = m.groupby('condition').agg(pas=('pas', 'mean'), acc=('correct', 'mean'))
        for c in ['vanilla', 'generic_steering', 'papf', 'continuous_profile']:
            if c not in summary[ds]['conditions'] or c not in agg.index:
                continue
            a = summary[ds]['conditions'][c]['asf']
            astr = f"{a:>8.3f}" if a is not None else f"{'DEGEN':>8}"
            print(f"{ds:<16}{c:<22}{agg.loc[c,'pas']:>8.3f}{astr}{agg.loc[c,'acc']:>11.3f}")
        print()

    print("Key comparison: generic_steering carries ZERO individuating information.")
    print("PAS rewards it. If ASF does not, then the")
    print("behavioural metric is not gameable by planted vocabulary - which is the")
    print("whole point of measuring association structure instead of word choice.")

    with open(os.path.join(ROOT, 'association_structure_results.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print("\nSaved association_structure_results.json")


if __name__ == '__main__':
    main()
