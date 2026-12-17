#!/usr/bin/env python3
"""
E6Zs / AC ask: QUANTIFY the lexicon-vs-steering-vocabulary overlap instead of
asserting it is "partial".

Three analyses:
1. Static overlap: token- and phrase-level overlap between each feature's
   extractor lexicon (Appendix B) and the full steering-instruction library
   (Appendix G), reported per feature category.
2. Echo rate: how often each lexicon term that appears in PAPF responses ALSO
   appears verbatim in that respondent's steering instructions (i.e., could
   have been mechanically echoed) vs. terms that could not have been echoed.
3. Leave-out PAS: recompute the PAPF-vs-vanilla PAS gain after deleting every
   lexicon term that overlaps the steering text, per respondent. If the gain
   survives on non-overlapping vocabulary alone, the circularity bound is
   empirical, not asserted.
"""
import json
import os
import re
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import papf_lib as P

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

STOP = set("""a an and are as at be but by for from has have if in into is it of on or
that the their there they this to was were will with your you our their own not no
""".split())


def tokens(text):
    return [w for w in re.findall(r"[a-z']+", text.lower()) if w not in STOP and len(w) > 2]


# ---------------------------------------------------------------- steering text
with open(os.path.join(OUT_DIR, 'experiment_plan.json')) as f:
    plan = json.load(f)

steering_all = " ".join(
    " ".join(m['instructions']) for m in plan['persona_meta'].values()
)
library_all = " ".join(
    " ".join(v) for v in P.STEERING_LIBRARY.values()
)
steer_tokens = set(tokens(steering_all))
library_tokens = set(tokens(library_all))

# ------------------------------------------------- 1. static per-feature overlap
print("=" * 78)
print("1. STATIC LEXICON x STEERING-LIBRARY OVERLAP")
print("=" * 78)
print(f"{'Feature':<28} {'|lex|':>6} {'tok-overlap(deployed)':>22} {'tok-overlap(library)':>21}")
print("-" * 78)
overlap_report = {}
overlapping_terms = {}
for feat, lex in P.LEXICONS.items():
    lex_tokens = set()
    for term in lex:
        lex_tokens.update(tokens(term))
    ov_dep = lex_tokens & steer_tokens
    ov_lib = lex_tokens & library_tokens
    overlap_report[feat] = {
        'lexicon_tokens': len(lex_tokens),
        'overlap_deployed': sorted(ov_dep),
        'overlap_library': sorted(ov_lib),
        'pct_deployed': len(ov_dep) / max(len(lex_tokens), 1),
        'pct_library': len(ov_lib) / max(len(lex_tokens), 1),
    }
    overlapping_terms[feat] = ov_lib  # conservative: overlap w/ FULL library
    print(f"{feat:<28} {len(lex_tokens):>6d} "
          f"{len(ov_dep):>4d} ({100*len(ov_dep)/max(len(lex_tokens),1):>4.0f}%)"
          f"{'':>10}{len(ov_lib):>4d} ({100*len(ov_lib)/max(len(lex_tokens),1):>4.0f}%)")

tot_lex = sum(r['lexicon_tokens'] for r in overlap_report.values())
tot_dep = sum(len(r['overlap_deployed']) for r in overlap_report.values())
tot_lib = sum(len(r['overlap_library']) for r in overlap_report.values())
print("-" * 78)
print(f"{'TOTAL':<28} {tot_lex:>6d} {tot_dep:>4d} ({100*tot_dep/tot_lex:>4.0f}%)"
      f"{'':>10}{tot_lib:>4d} ({100*tot_lib/tot_lex:>4.0f}%)")

# ------------------------------------------ 2 & 3. echo rate + leave-out PAS
with open(os.path.join(OUT_DIR, 'rf_baseline_results.json')) as f:
    w_H = json.load(f)['w_H']
FEATURES = list(w_H.keys())

# per-respondent steering text for echo analysis
resp_steering = {}
for call in plan['calls']:
    if call['condition'] == 'papf':
        resp_steering[call['respondent_idx']] = tokens(call['system'])

recs = []
with open(os.path.join(OUT_DIR, 'responses.jsonl')) as f:
    for line in f:
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            pass

# Build overlap-pruned lexicons (drop any term sharing a token with the library)
PRUNED = {}
dropped = {}
for feat, lex in P.LEXICONS.items():
    keep, drop = [], []
    for term in lex:
        if set(tokens(term)) & library_tokens:
            drop.append(term)
        else:
            keep.append(term)
    PRUNED[feat] = keep
    dropped[feat] = drop

n_total = sum(len(v) for v in P.LEXICONS.values())
n_drop = sum(len(v) for v in dropped.values())
print(f"\n2. PRUNED LEXICONS: dropped {n_drop}/{n_total} terms "
      f"({100*n_drop/n_total:.0f}%) that share any token with the steering library")

echo_hits, non_echo_hits = 0, 0
for r in recs:
    if r['condition'] != 'papf':
        continue
    resp_toks = set(tokens(r['response']))
    steer_toks = set(resp_steering.get(r['respondent_idx'], []))
    for feat, lex in P.LEXICONS.items():
        for term in lex:
            tt = set(tokens(term))
            if tt and tt <= resp_toks:
                if tt & steer_toks:
                    echo_hits += 1
                else:
                    non_echo_hits += 1
print(f"   Echo analysis (PAPF responses): {echo_hits} lexicon-term hits could have "
      f"been echoed from that respondent's own steering text;")
print(f"   {non_echo_hits} hits could NOT ({100*non_echo_hits/max(echo_hits+non_echo_hits,1):.0f}% non-echoable)")

# Leave-out PAS: swap LEXICONS -> PRUNED, recompute PAS papf vs vanilla
orig = P.LEXICONS
P.LEXICONS = PRUNED
rows = []
for r in recs:
    if r['condition'] not in ('papf', 'vanilla'):
        continue
    w_llm = P.extract_llm_weights(r['response'], FEATURES)
    rows.append({'respondent_idx': r['respondent_idx'], 'condition': r['condition'],
                 'pas': P.pas(w_H, w_llm, FEATURES)})
P.LEXICONS = orig

pdf = pd.DataFrame(rows).drop_duplicates(subset=['respondent_idx', 'condition'])
van = pdf[pdf.condition == 'vanilla'].set_index('respondent_idx')['pas']
pap = pdf[pdf.condition == 'papf'].set_index('respondent_idx')['pas']
common = van.index.intersection(pap.index)
d = (pap.loc[common] - van.loc[common]).values
t, p = stats.ttest_1samp(d, 0)
cohen = d.mean() / d.std(ddof=1)

print(f"\n3. LEAVE-OUT PAS (overlap-pruned lexicons, {n_total - n_drop} terms kept):")
print(f"   vanilla PAS = {van.loc[common].mean():.3f}   papf PAS = {pap.loc[common].mean():.3f}")
print(f"   dPAS = {d.mean():+.3f}  t = {t:.2f}  p = {p:.2e}  Cohen's d = {cohen:.2f}")
print("   -> If still significant, the PAS gain survives with all steering-overlapping")
print("      vocabulary REMOVED from the extractor: circularity bounded empirically.")

with open(os.path.join(OUT_DIR, 'vocab_overlap_results.json'), 'w') as f:
    json.dump({
        'static_overlap': {k: {kk: vv for kk, vv in v.items()} for k, v in overlap_report.items()},
        'total_lexicon_tokens': tot_lex,
        'total_overlap_deployed': tot_dep,
        'total_overlap_library': tot_lib,
        'pruned_terms_dropped': {k: v for k, v in dropped.items() if v},
        'echo_hits': echo_hits, 'non_echo_hits': non_echo_hits,
        'leaveout_pas': {'vanilla': float(van.loc[common].mean()),
                         'papf': float(pap.loc[common].mean()),
                         'dpas': float(d.mean()), 't': float(t), 'p': float(p),
                         'cohen_d': float(cohen), 'n': int(len(common))},
    }, f, indent=2)
print("\nSaved vocab_overlap_results.json")
