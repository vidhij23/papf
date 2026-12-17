#!/usr/bin/env python3
"""
DIS repair analysis.

Route 1 (schema-grounded text DIS, cached responses, no new calls):
  demo side  = mentions of the attributes actually injected via the
               DEMOGRAPHICS block (age / gender / education terms) — a closed
               class defined by the prompt schema, no theory labeling.
  issue side = political issue/policy content lexicon (disclosed as a lexicon).
  DIS_schema = (issue + a) / (issue + demo + 2a), a=0.5 Laplace smoothing,
  reported only where issue+demo >= MIN_EVIDENCE (sparsity fix).

Route 3 (counterfactual DIS, from dis_counterfactual responses):
  flip_demo = P(prediction changes | demographics swapped, profile fixed)
  flip_prof = P(prediction changes | profile swapped, demographics fixed)
  DIS_causal = flip_prof / (flip_demo + flip_prof)
  Manipulation check: vanilla_demoswap flip rate (vanilla carries ONLY
  demographics, so high sensitivity expected).
"""
import json
import os
import re
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import papf_lib as P

ANES_DIR = os.path.dirname(os.path.abspath(__file__))
CF_DIR = os.path.join(ANES_DIR, "dis_counterfactual")
MIN_EVIDENCE = 3
ALPHA = 0.5

DEMO_TERMS = {
    'age': [r"\bage\b", r"\baged\b", r"\byear[- ]old\b", r"\byears old\b",
            r"\bmiddle[- ]aged\b", r"\belderly\b", r"\byounger\b", r"\bolder\b"],
    'gender': [r"\bwoman\b", r"\bwomen\b", r"\bman\b", r"\bmen\b",
               r"\bmale\b", r"\bfemale\b", r"\bgender\b"],
    'education': [r"\beducation\b", r"\beducated\b", r"\bcollege\b", r"\bdegree\b",
                  r"\bhigh school\b", r"\bbachelor", r"\bmaster'?s\b",
                  r"\bdoctorate\b", r"\bgraduate\b", r"\bdiploma\b"],
}
ISSUE_TERMS = [r"\beconom(y|ic|ics)\b", r"\binflation\b", r"\bjobs?\b", r"\bwages?\b",
               r"\babortion\b", r"\bimmigration\b", r"\bborder\b", r"\bhealth ?care\b",
               r"\btax(es)?\b", r"\bcrime\b", r"\bguns?\b", r"\bdemocracy\b",
               r"\bclimate\b", r"\bforeign policy\b", r"\bpolic(y|ies)\b",
               r"\bcost of living\b", r"\bsocial security\b", r"\bmedicare\b",
               r"\btariffs?\b", r"\bukraine\b", r"\bisrael\b", r"\bwelfare\b",
               r"\bspending\b"]

DEMO_RE = [re.compile(p) for group in DEMO_TERMS.values() for p in group]
ISSUE_RE = [re.compile(p) for p in ISSUE_TERMS]


def schema_dis(text):
    t = text.lower()
    demo = sum(len(rx.findall(t)) for rx in DEMO_RE)
    issue = sum(len(rx.findall(t)) for rx in ISSUE_RE)
    value = (issue + ALPHA) / (issue + demo + 2 * ALPHA)
    return value, issue, demo


# ------------------------------------------------- Route 1 on cached responses
recs = []
with open(os.path.join(ANES_DIR, 'responses.jsonl')) as f:
    for line in f:
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            pass

rows = []
for r in recs:
    v, issue, demo = schema_dis(r['response'])
    rows.append({'respondent_idx': r['respondent_idx'], 'condition': r['condition'],
                 'dis_schema': v, 'issue_hits': issue, 'demo_hits': demo,
                 'evidence_ok': (issue + demo) >= MIN_EVIDENCE})
sdf = pd.DataFrame(rows).drop_duplicates(subset=['respondent_idx', 'condition'])

print("ROUTE 1 — schema-grounded DIS (higher = more issue-content, less")
print("demographic-attribute reliance in the text):")
print(f"{'Condition':<22} {'N(evid)':>8} {'DIS_schema':>11} {'issue/resp':>11} {'demo/resp':>10}")
r1_out = {}
for cond, g in sdf.groupby('condition'):
    ge = g[g.evidence_ok]
    r1_out[cond] = {'n_evidence_ok': int(len(ge)), 'n_total': int(len(g)),
                    'dis_schema': float(ge['dis_schema'].mean()) if len(ge) else None,
                    'issue_hits_mean': float(g['issue_hits'].mean()),
                    'demo_hits_mean': float(g['demo_hits'].mean())}
    v = r1_out[cond]
    print(f"{cond:<22} {v['n_evidence_ok']:>4d}/{v['n_total']:<4d} "
          f"{(v['dis_schema'] if v['dis_schema'] is not None else float('nan')):>10.3f} "
          f"{v['issue_hits_mean']:>11.2f} {v['demo_hits_mean']:>10.2f}")

# ------------------------------------------------- Route 3 counterfactual DIS
cf_path = os.path.join(CF_DIR, 'responses.jsonl')
r3_out = None
if os.path.exists(cf_path):
    cf = []
    with open(cf_path) as f:
        for line in f:
            try:
                cf.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    cfd = pd.DataFrame([{'respondent_idx': r['respondent_idx'], 'condition': r['condition'],
                         'pred': P.parse_final_answer(r['response'])} for r in cf])
    cfd = cfd.drop_duplicates(subset=['respondent_idx', 'condition'])

    main = pd.read_csv(os.path.join(ANES_DIR, 'experiment_metrics.csv'))
    base_preds = {c: main[main.condition == c].set_index('respondent_idx')['pred_vote']
                  for c in ['vanilla', 'continuous_profile']}

    def flip_rate(cf_cond, base_cond):
        g = cfd[cfd.condition == cf_cond].set_index('respondent_idx')['pred']
        b = base_preds[base_cond]
        common = g.index.intersection(b.index)
        both = pd.DataFrame({'cf': g.loc[common], 'base': b.loc[common]}).dropna()
        return float((both['cf'] != both['base']).mean()), len(both)

    f_vanilla, n1 = flip_rate('vanilla_demoswap', 'vanilla')
    f_demo, n2 = flip_rate('continuous_demoswap', 'continuous_profile')
    f_prof, n3 = flip_rate('continuous_profswap', 'continuous_profile')
    dis_causal = f_prof / (f_demo + f_prof) if (f_demo + f_prof) > 0 else None

    print("\nROUTE 3 — counterfactual DIS (reliance by intervention):")
    print(f"  Manipulation check  vanilla demo-swap flip rate:      {f_vanilla:.3f} (n={n1})")
    print(f"  continuous: demographics swapped, profile fixed:      {f_demo:.3f} (n={n2})")
    print(f"  continuous: profile swapped, demographics fixed:      {f_prof:.3f} (n={n3})")
    print(f"  DIS_causal = flip_prof/(flip_demo+flip_prof)        = "
          f"{dis_causal:.3f}" if dis_causal is not None else "  DIS_causal undefined")
    r3_out = {'vanilla_demoswap_flip': f_vanilla, 'continuous_demoswap_flip': f_demo,
              'continuous_profswap_flip': f_prof, 'dis_causal': dis_causal,
              'n': [n1, n2, n3]}
else:
    print("\nROUTE 3: counterfactual responses not present yet — rerun after the run completes.")

with open(os.path.join(ANES_DIR, 'dis_repair_results.json'), 'w') as f:
    json.dump({'route1_schema_dis': r1_out,
               'route1_params': {'min_evidence': MIN_EVIDENCE, 'alpha': ALPHA},
               'route3_counterfactual': r3_out}, f, indent=2)
print("\nSaved dis_repair_results.json")
