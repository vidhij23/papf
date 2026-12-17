#!/usr/bin/env python3
"""
E6Zs ask: sensitivity of the Appendix G activation rules to their thresholds.

Structural sensitivity (no LLM calls): sweep the DPS cutoffs and the MFP
activation multiplier over a +/-25% band around deployed values and measure
(a) how persona DPS assignments change, (b) how activated-foundation sets
change (Jaccard), across the sweep. If assignments are stable, the steering
prompts — and hence the LLM-side results — are unchanged for most personas
under reasonable threshold perturbations.
Run per dataset with --dir.
"""
import json
import os
import sys
import itertools
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import papf_lib as P

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
if '--dir' in sys.argv:
    OUT_DIR = sys.argv[sys.argv.index('--dir') + 1]

k25_path = os.path.join(OUT_DIR, 'psi_features_with_personas_k25.csv')
df = pd.read_csv(k25_path)
drop = {'vote_choice', 'INTERNAL_ID', 'persona_id'}
feature_cols = [c for c in df.columns if c not in drop and not c.startswith('demo_')]

norm = {}
for c in feature_cols:
    lo, hi = df[c].min(), df[c].max()
    norm[c] = (lambda v, lo=lo, hi=hi: 0.5 if hi == lo else (v - lo) / (hi - lo))
mu_norm = {pid: {c: float(norm[c](g[c].mean())) for c in feature_cols}
           for pid, g in df.groupby('persona_id')}
pids = sorted(mu_norm)
sizes = df['persona_id'].value_counts()


def assign_dps_param(mu, t_pid, t_emo, t_mr, t_ana, t_info, t_flex):
    s1 = (mu.get("political_identity_strength", 0) > t_pid
          or mu.get("emotional_reactivity", 0) > t_emo
          or mu.get("motivated_reasoning", 0) > t_mr)
    s2 = (mu.get("analytical_thinking", 0) > t_ana
          or mu.get("information_seeking", 0) > t_info
          or mu.get("cognitive_flexibility", 0) > t_flex)
    if s1 and not s2:
        return "S1-dominant"
    if s2 and not s1:
        return "S2-dominant"
    if s1 and s2:
        return "Mixed"
    return "Balanced"


def activate_param(mu_by_pid, mult):
    act = {pid: frozenset() for pid in mu_by_pid}
    out = {pid: set() for pid in mu_by_pid}
    for feat, key in P.MF_KEYS.items():
        vals = np.array([m.get(feat, np.nan) for m in mu_by_pid.values()])
        if np.all(np.isnan(vals)):
            continue
        th = np.nanmedian(vals) + mult * np.nanstd(vals)
        for pid, m in mu_by_pid.items():
            if not np.isnan(m.get(feat, np.nan)) and m[feat] > th:
                out[pid].add(key)
    return {pid: frozenset(s) for pid, s in out.items()}


DEPLOYED_DPS = (0.7, 0.6, 0.65, 0.7, 0.6, 0.65)
base_dps = {pid: assign_dps_param(mu_norm[pid], *DEPLOYED_DPS) for pid in pids}
base_mfp = activate_param(mu_norm, 0.5)

# ------------------------------------------------------------- DPS sweep
scales = [0.75, 0.875, 1.0, 1.125, 1.25]
dps_changed = []
for s in scales:
    ts = tuple(min(t * s, 0.99) for t in DEPLOYED_DPS)
    d = {pid: assign_dps_param(mu_norm[pid], *ts) for pid in pids}
    n_changed = sum(base_dps[p] != d[p] for p in pids)
    w_changed = sum(sizes[p] for p in pids if base_dps[p] != d[p]) / len(df)
    dps_changed.append({'scale': s, 'personas_changed': n_changed,
                        'population_share_changed': float(w_changed)})
    print(f"DPS thresholds x{s:<5}: {n_changed}/{len(pids)} personas change class "
          f"({100*w_changed:.0f}% of respondents affected)")

# ------------------------------------------------------------- MFP sweep
print()
mfp_changed = []
for mult in [0.25, 0.375, 0.5, 0.625, 0.75]:
    a = activate_param(mu_norm, mult)
    jacc = []
    for p in pids:
        u = base_mfp[p] | a[p]
        jacc.append(1.0 if not u else len(base_mfp[p] & a[p]) / len(u))
    n_changed = sum(base_mfp[p] != a[p] for p in pids)
    mfp_changed.append({'multiplier': mult, 'personas_changed': n_changed,
                        'mean_jaccard_vs_deployed': float(np.mean(jacc))})
    print(f"MFP multiplier {mult:<6}: {n_changed}/{len(pids)} persona foundation-sets change "
          f"(mean Jaccard vs deployed = {np.mean(jacc):.2f})")

with open(os.path.join(OUT_DIR, 'threshold_sensitivity_results.json'), 'w') as f:
    json.dump({'deployed_dps_thresholds': DEPLOYED_DPS,
               'dps_sweep': dps_changed, 'mfp_sweep': mfp_changed,
               'base_dps': {str(k): v for k, v in base_dps.items()},
               'base_mfp': {str(k): sorted(v) for k, v in base_mfp.items()}},
              f, indent=2)
print("\nSaved threshold_sensitivity_results.json")
