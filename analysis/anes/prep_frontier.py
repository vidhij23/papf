#!/usr/bin/env python3
"""
E3 — the information-alignment frontier.

The cross-model grid (E1b) showed PAS can be topped by a prompt that carries no
individuating information at all. The natural follow-up is to stop treating
conditioning as a set of named arms and start treating it as a quantity: how
much information about *this specific person* does the prompt carry, and how
does fidelity move as that quantity grows?

Each arm below adds individuating information on top of the same demographics
block every arm (including vanilla) receives. "Bits" is the log2 of the number
of distinct values the arm can take across the 1001-respondent pool - an
information-capacity ceiling for how finely the prompt can distinguish people,
not an estimate of mutual information with the vote.

  party_only          7-point party ID bucket                         (~2.8 bits)
  persona_label       persona name only, no feature values            (~2.3 bits)
  top1 / top3 / top5  the k features with the largest human RF weight,
                      with this respondent's values                   (continuous)

Existing arms complete the curve: vanilla and generic_steering sit at 0 bits of
individuating psychological information; continuous_profile is the full
17-feature profile; papf is persona + steering + top-5 profile.

Everything else is held fixed: same 1001 respondents as the E5b expansion, same
question block, same demographics, same model and temperature.
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import papf_lib as P

ANES_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ANES_DIR, "frontier")
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(ANES_DIR, 'psi_features_with_personas_k25.csv'))
with open(os.path.join(ANES_DIR, 'experiment_plan.json')) as f:
    base_plan = json.load(f)
persona_meta = base_plan['persona_meta']

# Reuse the base experiment's 252 respondents so every frontier arm is paired
# with cached vanilla / generic / papf / continuous responses at no extra cost.
# Sized per the stopping rule in icml_plan.md 3.1: the N=252 -> N=1001 expansion
# moved main effects by 0.003-0.007, and the paired SE on a PAS difference at
# N=252 is ~0.01, which resolves the ~0.02-0.03 steps expected between adjacent
# frontier arms. Pass --full to run the 1001-respondent sample instead if a
# later adequacy check shows adjacent arms are not separable.
if '--full' in sys.argv:
    plan_src = os.path.join(ANES_DIR, 'calib_expansion', 'experiment_plan.json')
else:
    plan_src = os.path.join(ANES_DIR, 'experiment_plan.json')
with open(plan_src) as f:
    sample_idx = sorted({c['respondent_idx'] for c in json.load(f)['calls']})
sample = df.loc[sample_idx]
print(f"Sample: {len(sample)} respondents (paired with {os.path.basename(os.path.dirname(plan_src))})")

feature_cols = [c for c in df.columns
                if c not in ('vote_choice', 'persona_id') and not c.startswith('demo_')]

# Rank features by the human RF importance vector (w_H), not by LLM behavior.
with open(os.path.join(ANES_DIR, 'rf_baseline_results.json')) as f:
    w_H = json.load(f)['w_H']
ranked = [f for f in sorted(w_H, key=w_H.get, reverse=True) if f in feature_cols]
print(f"Top-5 human-predictive features: {ranked[:5]}")

PARTY_BUCKETS = [
    (0.0, "an independent with no party leaning"),
    (0.34, "an independent who leans toward a party"),
    (0.67, "a weak partisan"),
    (1.01, "a strong partisan"),
]


def party_label(v):
    for hi, lab in PARTY_BUCKETS:
        if v <= hi:
            return lab
    return PARTY_BUCKETS[-1][1]


# --- display normalization -------------------------------------------------
# Bug found while inspecting frontier prompts: emotional_reactivity is the raw
# variance of 0-100 feeling thermometers, so it renders as e.g. "732.50" under a
# header that says "0-1 scales". It is the only one of the 17 features off-scale
# (range [0, 3333]). Every conditioned arm in every experiment so far shows that
# same raw value, so existing cross-condition comparisons are internally
# consistent -- but a frontier curve is not: top1 shows an on-scale feature and
# top3 introduces the off-scale one, so a dip at top3 could be a presentation
# artifact rather than an information effect.
#
# Fix: min-max normalize every feature for display in the frontier arms, and add
# a `continuous_norm` arm (full profile, normalized display) so the difference
# against the cached `continuous_profile` arm *measures* the artifact instead of
# leaving it confounded.
_lo = df[feature_cols].min()
_hi = df[feature_cols].max()


def disp(row, f):
    rng = _hi[f] - _lo[f]
    return 0.5 if rng <= 0 else (row[f] - _lo[f]) / rng


def partial_profile_block(row, feats):
    lines = [f"  - {f}: {disp(row, f):.2f} ({P.FEATURE_INTERPRETATION.get(f, f)})" for f in feats]
    return ("PSYCHOLOGICAL PROFILE (%d feature%s, each scaled 0-1):\n"
            % (len(feats), "" if len(feats) == 1 else "s") + "\n".join(lines))


def build_party_only(row):
    sys_p = f"""You are simulating an American voter.

POLITICAL IDENTITY:
  This person is {party_label(row['political_identity_strength'])}.

{P.demographics_block(row)}

IMPORTANT: Respond as this person would."""
    return sys_p, P.QUESTION_BLOCK


def build_persona_label(row):
    meta = persona_meta[str(int(row['persona_id']))]
    sys_p = f"""You are simulating a person of a specific psychological type.

=== PERSONA TYPE: {meta['persona_type']} ===

{P.demographics_block(row)}

IMPORTANT: Respond as this persona type would."""
    return sys_p, P.QUESTION_BLOCK


def build_topk(row, k):
    sys_p = f"""You are simulating a person with a specific psychological profile.

{partial_profile_block(row, ranked[:k])}

{P.demographics_block(row)}

IMPORTANT: Respond as this person would, consistent with the profile above."""
    return sys_p, P.QUESTION_BLOCK


ARMS = {
    'party_only': build_party_only,
    'persona_label': build_persona_label,
    'top1': lambda r: build_topk(r, 1),
    'top3': lambda r: build_topk(r, 3),
    'top5': lambda r: build_topk(r, 5),
    # Full profile with the same normalized display as the top-k arms: the
    # right-hand endpoint of the frontier, and a direct measure of the
    # presentation artifact when compared against the cached continuous arm.
    'continuous_norm': lambda r: build_topk(r, len(feature_cols)),
}

# Information capacity: log2(distinct prompt-distinguishable states in the pool)
capacity = {}
capacity['party_only'] = math.log2(sample['political_identity_strength']
                                   .map(party_label).nunique())
capacity['persona_label'] = math.log2(sample['persona_id'].nunique())
for k in (1, 3, 5):
    distinct = sample[ranked[:k]].round(2).drop_duplicates().shape[0]
    capacity[f'top{k}'] = math.log2(distinct)
capacity['continuous_norm'] = capacity['continuous_profile'] = math.log2(
    sample[feature_cols].round(2).drop_duplicates().shape[0])
capacity['vanilla'] = 0.0
capacity['generic_steering'] = 0.0

print("\nIndividuating-information capacity (bits, log2 distinct prompt states):")
for a, b in sorted(capacity.items(), key=lambda kv: kv[1]):
    print(f"  {a:<22} {b:5.2f}")

calls = []
for idx, row in sample.iterrows():
    for arm, fn in ARMS.items():
        s, u = fn(row)
        calls.append({'respondent_idx': int(idx), 'persona_id': int(row['persona_id']),
                      'condition': arm, 'true_vote': row['vote_choice'],
                      'system': s, 'user': u})

with open(os.path.join(OUT_DIR, 'experiment_plan.json'), 'w') as f:
    json.dump({'model': base_plan['model'], 'temperature': base_plan['temperature'],
               'n_respondents': len(sample), 'n_calls': len(calls),
               'arms': list(ARMS), 'information_capacity_bits': capacity,
               'ranked_features': ranked, 'calls': calls}, f, indent=1)

import shutil
shutil.copy(os.path.join(ANES_DIR, 'rf_baseline_results.json'), OUT_DIR)
print(f"\nSaved {OUT_DIR}/experiment_plan.json ({len(calls)} calls, "
      f"{len(ARMS)} arms x {len(sample)} respondents)")
