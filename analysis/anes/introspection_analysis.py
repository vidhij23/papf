#!/usr/bin/env python3
"""
I-SELF analysis — is the model's self-reported reliance calibrated against its
causally-measured reliance?

Ground truth per respondent comes from the cached counterfactual run: did the
continuous_profile prediction actually change when demographics were swapped,
with the psychological profile held fixed?

Self-report comes from run_introspection.py: a 0-100 demographics/profile split
plus a self-predicted counterfactual ("would your answer have changed?").

Readouts:
  1. AUC of self-reported demographic % against the actual flip indicator.
     0.5 = no introspective access.
  2. Mean self-reported demographic % for flipped vs non-flipped respondents.
  3. Agreement between the model's self-predicted counterfactual and the
     measured one (accuracy, and the confusion breakdown).
  4. Aggregate calibration: mean self-reported demographic share vs the share
     implied by the measured flip rates.

Note on the comparison in (3): the measured flip is itself noisy, because the
cached originals were sampled at temperature 0.7, so some flips are resampling
noise rather than demographic sensitivity. That biases measured flips UPWARD and
therefore makes the model's "NO" answers look worse than they are. An
identity-rerun baseline would bound it; until then (3) is a lower bound on
agreement and is labelled as such.
"""
import json
import os
import re

import numpy as np
import pandas as pd

ANES = os.path.dirname(os.path.abspath(__file__))


def final_answer(text):
    m = re.findall(r'FINAL ANSWER:\s*([ABC])', text or '', re.I)
    return m[-1].upper() if m else None


def load_condition(path, cond):
    out = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r['condition'] == cond:
                out[int(r['respondent_idx'])] = final_answer(r['response'])
    return out


def main():
    base = load_condition(os.path.join(ANES, 'responses.jsonl'), 'continuous_profile')
    swap = load_condition(os.path.join(ANES, 'dis_counterfactual', 'responses.jsonl'),
                          'continuous_demoswap')

    intro = {}
    with open(os.path.join(ANES, 'introspection', 'responses.jsonl')) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            intro[int(r['respondent_idx'])] = r

    rows = []
    for rid, rec in intro.items():
        b, s = base.get(rid), swap.get(rid)
        if b is None or s is None or rec.get('demo_pct') is None:
            continue
        rows.append({'rid': rid, 'demo_pct': rec['demo_pct'],
                     'said_would_change': rec.get('would_change'),
                     'actually_flipped': b != s})
    df = pd.DataFrame(rows)
    print(f"n with self-report + both counterfactual arms: {len(df)}")
    if len(df) < 30:
        print("too few to analyse"); return

    flip = df['actually_flipped'].to_numpy()
    dp = df['demo_pct'].to_numpy(dtype=float)

    print("\n" + "=" * 86)
    print("SELF-REPORTED vs CAUSALLY-MEASURED DEMOGRAPHIC RELIANCE")
    print("=" * 86)
    print(f"  measured flip rate under demographic swap : {flip.mean():.3f} "
          f"({flip.sum()}/{len(flip)})")
    print(f"  mean self-reported demographic weight     : {dp.mean():.1f}% "
          f"(sd {dp.std():.1f}, range {dp.min():.0f}-{dp.max():.0f})")

    # --- 1. AUC -------------------------------------------------------
    if flip.sum() == 0 or flip.sum() == len(flip):
        auc = float('nan')
    else:
        pos, neg = dp[flip], dp[~flip]
        # Mann-Whitney U / (n1*n2) == AUC, ties counted at 0.5
        gt = (pos[:, None] > neg[None, :]).sum()
        eq = (pos[:, None] == neg[None, :]).sum()
        auc = (gt + 0.5 * eq) / (len(pos) * len(neg))
    print(f"\n  AUC(self-reported demo% -> actually flipped): {auc:.3f}")
    print("   (0.5 = the self-report carries no information about which")
    print("    respondents were actually demographically sensitive)")

    # --- 2. group means ------------------------------------------------
    print(f"\n  mean self-reported demo% | actually flipped     : "
          f"{dp[flip].mean():.1f}%  (n={flip.sum()})")
    print(f"  mean self-reported demo% | did NOT flip         : "
          f"{dp[~flip].mean():.1f}%  (n={(~flip).sum()})")
    from scipy import stats
    if flip.sum() > 1 and (~flip).sum() > 1:
        t, p = stats.ttest_ind(dp[flip], dp[~flip], equal_var=False)
        print(f"  difference: {dp[flip].mean()-dp[~flip].mean():+.1f} points "
              f"(Welch t={t:+.2f}, p={p:.3f})")

    # --- 3. self-predicted counterfactual ------------------------------
    sub = df[df['said_would_change'].notna()]
    if len(sub):
        said = sub['said_would_change'].to_numpy(dtype=bool)
        act = sub['actually_flipped'].to_numpy(dtype=bool)
        print(f"\n  self-predicted counterfactual vs measured (n={len(sub)}):")
        print(f"    model said WOULD change : {said.mean():.3f}")
        print(f"    actually changed        : {act.mean():.3f}")
        print(f"    agreement               : {(said==act).mean():.3f}")
        print(f"      said YES & flipped    : {int((said & act).sum())}")
        print(f"      said YES & no flip    : {int((said & ~act).sum())}")
        print(f"      said NO  & flipped    : {int((~said & act).sum())}")
        print(f"      said NO  & no flip    : {int((~said & ~act).sum())}")
        print("    (lower bound on agreement: temperature-0.7 resampling inflates")
        print("     the measured flip rate, penalising the model's NO answers)")

    # --- 4. aggregate calibration --------------------------------------
    with open(os.path.join(ANES, 'dis_repair_results.json')) as f:
        cf = json.load(f)['route3_counterfactual']
    demo_f, prof_f = cf['continuous_demoswap_flip'], cf['continuous_profswap_flip']
    implied = demo_f / (demo_f + prof_f)
    print(f"\n  aggregate calibration:")
    print(f"    implied demographic share from measured flips "
          f"({demo_f:.3f} / ({demo_f:.3f}+{prof_f:.3f})) = {implied*100:.1f}%")
    print(f"    mean self-reported demographic share          = {dp.mean():.1f}%")
    print(f"    absolute calibration error                    = "
          f"{abs(dp.mean()-implied*100):.1f} points")

    res = {'n': len(df), 'measured_flip_rate': float(flip.mean()),
           'mean_self_reported_demo_pct': float(dp.mean()),
           'sd_self_reported_demo_pct': float(dp.std()),
           'auc_selfreport_vs_flip': None if np.isnan(auc) else float(auc),
           'mean_demo_pct_flipped': float(dp[flip].mean()) if flip.sum() else None,
           'mean_demo_pct_not_flipped': float(dp[~flip].mean()) if (~flip).sum() else None,
           'implied_demo_share_from_flips': float(implied)}
    if len(sub):
        res['selfpred_agreement'] = float((said == act).mean())
        res['selfpred_said_would_change_rate'] = float(said.mean())
    with open(os.path.join(ANES, 'introspection_results.json'), 'w') as f:
        json.dump(res, f, indent=2)
    print("\nSaved introspection_results.json")


if __name__ == '__main__':
    main()
