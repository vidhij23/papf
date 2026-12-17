#!/usr/bin/env python3
"""
E5 — Distributional calibration / homogenization.

Accuracy says whether individual predictions are right. It says nothing about
whether a *simulated population* reproduces the structure of the real one.
Prior work (Santurkar et al. 2023; Bisbee et al. 2024) finds LLM "silicon
samples" collapse opinion variance and flatten subgroup differences. This
script measures that directly on the cached predictions.

Metrics, per condition, vs. the real respondents in the same sample:
  TVD            total-variation distance between predicted and true marginal
                 vote distributions (0 = identical, 1 = disjoint)
  entropy_ratio  H(predicted) / H(true); < 1 = diversity collapse
  modal_share    fraction of respondents assigned the single most common
                 predicted class (true modal share given for reference)
  subgroup_disc  "subgroup discrimination": SD across subgroups of the
                 predicted rate of the majority class, divided by the same SD
                 computed on true votes. 1.0 = reproduces real between-group
                 spread; 0 = predicts every subgroup identically (homogenized);
                 > 1 = caricature (exaggerates group differences)

Sample-adequacy: every statistic is bootstrapped over respondents (2000 draws)
so the CI width at the deployed N is reported alongside the point estimate.
If a CI is narrow relative to the between-condition gap, more respondents buy
nothing; if it is wide, the paper needs a larger LLM-evaluated sample.
"""
import json
import os
import sys
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
N_BOOT = 2000
rng = np.random.default_rng(0)

# per-dataset: metrics file, feature file, outcome column, subgroup builders
DATASETS = {
    'anes': {
        'metrics': 'anes/experiment_metrics.csv',
        'features': 'anes/psi_features_with_personas_k25.csv',
        'truth': 'vote_choice',
        'subgroups': {
            'gender': lambda d: d['demo_gender'],
            'education': lambda d: d['demo_education'],
            'age_band': lambda d: pd.cut(d['demo_age'], [17, 34, 49, 64, 120],
                                         labels=['18-34', '35-49', '50-64', '65+']),
            'persona': lambda d: d['persona_id'],
        },
    },
    'anes_n1001': {   # E5b expansion: same design, 1001 respondents, 3 conditions
        'metrics': 'anes/calib_expansion/experiment_metrics.csv',
        'features': 'anes/psi_features_with_personas_k25.csv',
        'truth': 'vote_choice',
        'subgroups': {
            'gender': lambda d: d['demo_gender'],
            'education': lambda d: d['demo_education'],
            'age_band': lambda d: pd.cut(d['demo_age'], [17, 34, 49, 64, 120],
                                         labels=['18-34', '35-49', '50-64', '65+']),
            'persona': lambda d: d['persona_id'],
        },
    },
    'battleground': {
        'metrics': 'battleground/experiment_metrics.csv',
        'features': 'battleground/psi_features_with_personas_k25.csv',
        'truth': 'vote_choice',
        'subgroups': {
            'gender': lambda d: d['demo_gender'],
            'education': lambda d: d['demo_education'],
            'age_band': lambda d: pd.cut(d['demo_age'], [17, 34, 49, 64, 120],
                                         labels=['18-34', '35-49', '50-64', '65+']),
            'state': lambda d: d['demo_state'],
            'persona': lambda d: d['persona_id'],
        },
    },
    'wvs': {
        'metrics': 'wvs/experiment_metrics.csv',
        'features': 'wvs/psi_features_with_personas_k25.csv',
        'truth': 'outcome',
        'subgroups': {
            'sex': lambda d: d['Q260'],
            'education': lambda d: pd.cut(d['Q275'], [-1, 2, 5, 9], labels=['low', 'mid', 'high']),
            'age_band': lambda d: pd.cut(d['Q262'], [17, 34, 49, 64, 120],
                                         labels=['18-34', '35-49', '50-64', '65+']),
            'country': lambda d: d['B_COUNTRY_ALPHA'],
            'persona': lambda d: d['persona_id'],
        },
    },
}

MIN_CELL = 8  # subgroups smaller than this are dropped from the spread estimate


def normalize(v):
    return 'Other' if v == 'Other/Undecided' else v


def tvd(pred, true, classes):
    p = np.array([(pred == c).mean() for c in classes])
    q = np.array([(true == c).mean() for c in classes])
    return 0.5 * np.abs(p - q).sum()


def entropy(vals, classes):
    p = np.array([(vals == c).mean() for c in classes])
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def subgroup_rates(labels, pred, true, target):
    """Per-subgroup rate of `target` under predictions and under truth.

    Returns paired arrays over cells with >= MIN_CELL members.
    """
    p_rates, t_rates = [], []
    for _, idx in pd.Series(range(len(labels))).groupby(labels.values, observed=True):
        if len(idx) >= MIN_CELL:
            p_rates.append((pred.iloc[idx.values] == target).mean())
            t_rates.append((true.iloc[idx.values] == target).mean())
    return np.array(p_rates), np.array(t_rates)


def subgroup_spread(labels, outcomes, target):
    """SD across subgroups of the rate of `target`, using cells >= MIN_CELL.

    NOTE: retained only for the ratio statistic reported in the first pass. The
    ratio is structurally unstable -- its denominator (true between-group
    spread) can be near zero -- and the N=252 -> N=1001 expansion shrank its CI
    exactly as 1/sqrt(N) predicts (4.47 -> 2.46) without reaching adequacy;
    extrapolating, it would need N ~= 29,000, more than ANES contains. The
    bounded statistics in subgroup_metrics() replace it for all paper claims.
    """
    rates = []
    for _, idx in pd.Series(range(len(labels))).groupby(labels.values, observed=True):
        if len(idx) >= MIN_CELL:
            rates.append((outcomes.iloc[idx.values] == target).mean())
    return float(np.std(rates)) if len(rates) >= 2 else np.nan


def analyze(ds_name, cfg):
    m = pd.read_csv(os.path.join(BASE, cfg['metrics']))
    feats = pd.read_csv(os.path.join(BASE, cfg['features']))

    m['true_vote'] = m['true_vote'].map(normalize)
    m['pred_vote'] = m['pred_vote'].map(lambda v: normalize(v) if isinstance(v, str) else v)
    m = m.dropna(subset=['pred_vote'])

    # join demographics by positional index (metrics carry the row index)
    feats = feats.reset_index().rename(columns={'index': 'respondent_idx'})
    keep = ['respondent_idx'] + [c for c in feats.columns
                                 if c.startswith('demo_') or c in
                                 ('persona_id', 'Q260', 'Q262', 'Q275', 'B_COUNTRY_ALPHA')]
    m = m.merge(feats[keep], on='respondent_idx', how='left', suffixes=('', '_f'))
    if 'persona_id_f' in m.columns:
        m['persona_id'] = m['persona_id_f']

    classes = sorted(set(m['true_vote'].dropna()) | set(m['pred_vote'].dropna()))
    target = m['true_vote'].value_counts().idxmax()  # majority class

    print(f"\n{'='*92}\n{ds_name.upper()}  (classes={classes}, majority={target})\n{'='*92}")
    header = (f"{'Condition':<22} {'N':>4} {'TVD':>16} {'entropy ratio':>17} "
              f"{'modal share':>14} {'sg spread gap':>17} {'sg MAE':>15}")
    print(header)
    print("-" * len(header))

    out = {}
    for cond, g in m.groupby('condition'):
        g = g.reset_index(drop=True)
        n = len(g)
        H_true = entropy(g['true_vote'], classes)

        def stats_for(sample):
            pred, true = sample['pred_vote'], sample['true_vote']
            s = {
                'tvd': tvd(pred, true, classes),
                'entropy_ratio': (entropy(pred, classes) / H_true) if H_true > 0 else np.nan,
                'modal_share': max((pred == c).mean() for c in classes),
            }
            # Bounded subgroup statistics (replace the unstable SD ratio):
            #   sg_spread_gap = SD_pred - SD_true, in rate units. 0 = matches
            #     real between-group spread; < 0 = flattens group differences
            #     (homogenization); > 0 = exaggerates them.
            #   sg_mae = mean |predicted rate - true rate| across cells. 0 =
            #     every subgroup's rate reproduced exactly.
            discs, gaps, maes = [], [], []
            for _, fn in cfg['subgroups'].items():
                try:
                    lab = fn(sample)
                except Exception:
                    continue
                p_r, t_r = subgroup_rates(lab, pred, true, target)
                if len(p_r) < 2:
                    continue
                gaps.append(float(np.std(p_r) - np.std(t_r)))
                maes.append(float(np.mean(np.abs(p_r - t_r))))
                sd_t = float(np.std(t_r))
                if sd_t > 1e-9:
                    discs.append(float(np.std(p_r)) / sd_t)
            s['subgroup_disc'] = float(np.mean(discs)) if discs else np.nan      # legacy ratio
            s['sg_spread_gap'] = float(np.mean(gaps)) if gaps else np.nan        # bounded
            s['sg_mae'] = float(np.mean(maes)) if maes else np.nan               # bounded
            return s

        point = stats_for(g)
        boots = {k: [] for k in point}
        for _ in range(N_BOOT):
            bs = g.iloc[rng.integers(0, n, n)]
            for k, v in stats_for(bs).items():
                boots[k].append(v)
        ci = {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
              for k, v in boots.items()}

        out[cond] = {'n': int(n), 'true_modal_share': float((g['true_vote'] == target).mean()),
                     **{k: {'point': float(point[k]), 'ci95': ci[k]} for k in point}}

        def fmt(k, w):
            lo, hi = ci[k]
            return f"{point[k]:.2f} [{lo:.2f},{hi:.2f}]".rjust(w)

        print(f"{cond:<22} {n:>4d} {fmt('tvd',16)} {fmt('entropy_ratio',17)} "
              f"{fmt('modal_share',14)} {fmt('sg_spread_gap',17)} {fmt('sg_mae',15)}")

    print(f"{'[real respondents]':<22} {len(m[m.condition=='vanilla']):>4d} "
          f"{'0.00':>16} {'1.00':>17} "
          f"{m[m.condition=='vanilla']['true_vote'].value_counts(normalize=True).max():>14.2f} "
          f"{'0.00':>17} {'0.00':>15}")
    return out


results = {}
for name, cfg in DATASETS.items():
    try:
        results[name] = analyze(name, cfg)
    except Exception as e:
        print(f"\n{name}: SKIPPED ({type(e).__name__}: {e})")

with open(os.path.join(BASE, 'calibration_results.json'), 'w') as f:
    json.dump(results, f, indent=2)

# ------------------------------------------------- sample-adequacy verdict
print(f"\n{'='*92}\nSAMPLE ADEQUACY: CI half-width vs. vanilla-to-best-condition gap\n{'='*92}")
print(f"{'Dataset':<14} {'Metric':<16} {'gap':>8} {'widest CI half-width':>22} {'verdict':>12}")
print("-" * 92)
for ds, conds in results.items():
    for metric in ['entropy_ratio', 'tvd', 'sg_spread_gap', 'sg_mae']:
        pts = {c: v[metric]['point'] for c, v in conds.items() if not np.isnan(v[metric]['point'])}
        if 'vanilla' not in pts or len(pts) < 2:
            continue
        others = {c: p for c, p in pts.items() if c != 'vanilla'}
        best = max(others, key=lambda c: abs(others[c] - pts['vanilla']))
        gap = abs(others[best] - pts['vanilla'])
        half = max((v[metric]['ci95'][1] - v[metric]['ci95'][0]) / 2
                   for v in conds.values() if not np.isnan(v[metric]['point']))
        verdict = "adequate" if gap > 2 * half else ("marginal" if gap > half else "EXPAND")
        print(f"{ds:<14} {metric:<16} {gap:>8.2f} {half:>22.2f} {verdict:>12}")

print("\nSaved calibration_results.json")
