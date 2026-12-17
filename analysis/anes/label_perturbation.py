#!/usr/bin/env python3
"""
bCVn ask: DPB and DIS are "fully determined by which features humans labeled",
and different defensible labelings would shift the numbers — no sensitivity
analysis reported.

Analysis (per dataset, on cached responses — no API calls):
1. Perturbation sweep: for k = 1..3, resample the S1/S2 (and issue/demo)
   assignments by flipping k randomly-chosen features' labels, 200 draws per k.
   For each draw recompute per-respondent DPB/DIS and the condition-level
   ORDERING (vanilla vs papf vs continuous) plus the sign of the papf-vanilla
   delta. Report how often the qualitative conclusions survive.
2. Ambiguous-feature stress test: flip the labels most plausibly contestable
   a priori (fairness_foundation S2->S1; loss_aversion issue->demo;
   motivated_reasoning demo->issue) simultaneously and report the metric
   deltas under that adversarial-but-defensible labeling.
"""
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import papf_lib as P

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
if '--dir' in sys.argv:
    OUT_DIR = sys.argv[sys.argv.index('--dir') + 1]
if '--wvs' in sys.argv:
    P.apply_wvs_profile()

with open(os.path.join(OUT_DIR, 'rf_baseline_results.json')) as f:
    w_H = json.load(f)['w_H']
FEATURES = list(w_H.keys())

S1 = [f for f in P.S1_FEATURES if f in FEATURES]
S2 = [f for f in P.S2_FEATURES if f in FEATURES]
ISSUE = [f for f in P.ISSUE_FEATURES if f in FEATURES]
DEMO = [f for f in P.DEMO_FEATURES if f in FEATURES]

# cache extracted weights once per response
recs = []
with open(os.path.join(OUT_DIR, 'responses.jsonl')) as f:
    for line in f:
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            pass
seen = set()
cached = []
for r in recs:
    key = (r['respondent_idx'], r['condition'])
    if key in seen:
        continue
    seen.add(key)
    cached.append({'condition': r['condition'],
                   'w': P.extract_llm_weights(r['response'], FEATURES)})
print(f"{os.path.basename(OUT_DIR)}: cached weights for {len(cached)} responses")
EPS = 1e-8


def metric(w, group_a, group_b):
    """generic ratio mean(b)/(mean(a)+mean(b)) — DPB with (S1,S2), DIS with (DEMO,ISSUE)"""
    a = np.mean([w.get(f, 0.0) for f in group_a]) if group_a else np.nan
    b = np.mean([w.get(f, 0.0) for f in group_b]) if group_b else np.nan
    return b / (a + b + EPS)


def condition_means(s1, s2, issue, demo):
    rows = {}
    for c in cached:
        rows.setdefault(c['condition'], []).append(
            (metric(c['w'], s1, s2), metric(c['w'], demo, issue)))
    return {cond: (float(np.mean([v[0] for v in vals])), float(np.mean([v[1] for v in vals])))
            for cond, vals in rows.items()}


base = condition_means(S1, S2, ISSUE, DEMO)
print("\nDeployed labeling (DPB, DIS) per condition:")
for c, (dpb, dis) in sorted(base.items()):
    print(f"  {c:<22} DPB={dpb:.3f}  DIS={dis:.3f}")

base_dpb_order = base['papf'][0] < base['vanilla'][0]  # papf shifts toward S1 (lower DPB)

rng = np.random.default_rng(0)
print("\n1. RANDOM LABEL-FLIP SWEEP (200 draws per k):")
print(f"{'k flips':>8} {'DPB papf<vanilla holds':>24} {'|dDPB| range':>16} {'|dDIS| range':>16}")
sweep = []
for k in (1, 2, 3):
    holds = 0
    ddpbs, ddiss = [], []
    for _ in range(200):
        s1, s2 = list(S1), list(S2)
        issue, demo = list(ISSUE), list(DEMO)
        flip_dp = rng.choice(len(S1) + len(S2), size=k, replace=False)
        for ix in flip_dp:
            if ix < len(S1):
                f = S1[ix]
                if f in s1:
                    s1.remove(f); s2.append(f)
            else:
                f = S2[ix - len(S1)]
                if f in s2:
                    s2.remove(f); s1.append(f)
        flip_di = rng.choice(len(ISSUE) + len(DEMO), size=k, replace=False)
        for ix in flip_di:
            if ix < len(ISSUE):
                f = ISSUE[ix]
                if f in issue:
                    issue.remove(f); demo.append(f)
            else:
                f = DEMO[ix - len(ISSUE)]
                if f in demo:
                    demo.remove(f); issue.append(f)
        m = condition_means(s1, s2, issue, demo)
        if (m['papf'][0] < m['vanilla'][0]) == base_dpb_order:
            holds += 1
        ddpbs.append(abs(m['papf'][0] - base['papf'][0]))
        ddiss.append(abs(m['papf'][1] - base['papf'][1]))
    sweep.append({'k': k, 'dpb_direction_holds_pct': holds / 200,
                  'papf_dpb_shift_p90': float(np.percentile(ddpbs, 90)),
                  'papf_dis_shift_p90': float(np.percentile(ddiss, 90))})
    print(f"{k:>8} {100*holds/200:>23.0f}% {np.percentile(ddpbs,90):>16.3f} {np.percentile(ddiss,90):>16.3f}")

# 2. adversarial-but-defensible relabeling (political schema only)
adv = None
if 'fairness_foundation' in FEATURES:
    s1 = list(S1) + ['fairness_foundation']
    s2 = [f for f in S2 if f != 'fairness_foundation']
    issue = [f for f in ISSUE if f != 'loss_aversion'] + ['motivated_reasoning']
    demo = [f for f in DEMO if f != 'motivated_reasoning'] + ['loss_aversion']
    m = condition_means(s1, s2, issue, demo)
    adv = {c: {'dpb': v[0], 'dis': v[1]} for c, v in m.items()}
    print("\n2. ADVERSARIAL-BUT-DEFENSIBLE RELABELING "
          "(fairness->S1, loss_aversion->demo, motivated_reasoning->issue):")
    for c in sorted(m):
        print(f"  {c:<22} DPB={m[c][0]:.3f} (was {base[c][0]:.3f})  "
              f"DIS={m[c][1]:.3f} (was {base[c][1]:.3f})")
    print(f"  papf-vanilla DPB direction preserved: "
          f"{(m['papf'][0] < m['vanilla'][0]) == base_dpb_order}")

with open(os.path.join(OUT_DIR, 'label_perturbation_results.json'), 'w') as f:
    json.dump({'deployed': {c: {'dpb': v[0], 'dis': v[1]} for c, v in base.items()},
               'random_flip_sweep': sweep, 'adversarial_relabeling': adv}, f, indent=2)
print("\nSaved label_perturbation_results.json")
