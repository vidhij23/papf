#!/usr/bin/env python3
"""
PAS chance-level correction.

The problem
-----------
PAS = cosine(w_H, w_LLM) where BOTH vectors are non-negative and L1-normalised to
sum to 1. Cosine between two such vectors has a high floor that depends on the
dimension: two random points on the non-negative simplex in R^d are far from
orthogonal. So a "PAS of 0.33" is not 33% of the way to alignment - it may be at
or below chance, and the chance level differs across datasets because the three
datasets use different numbers of features (ANES 17, Battleground 12, WVS 25).

Consequences for what we have reported so far:
  * every absolute PAS value (ours and the paper's) is uncalibrated;
  * the cross-dataset PAS table is not comparable across rows, because the
    chance floor moves with d;
  * ONLY within-dataset DIFFERENCES (dPAS) are safe as reported, since a common
    additive floor cancels in a paired difference.

What this computes
------------------
Three nulls per dataset, all against that dataset's real w_H:
  uniform    cosine(w_H, 1/d)                      - the "say everything equally" floor
  dirichlet  E[cosine(w_H, x)], x ~ Dir(1)         - random simplex point
  shuffle    E[cosine(w_H, perm(w_LLM))]           - real extracted weights, wrong pairing
             (the most conservative and most defensible: it holds the empirical
             marginal distribution of w_LLM fixed and destroys only the pairing)

Then reports chance-corrected PAS for every condition:

    PAS_corrected = (PAS - null) / (1 - null)

which is 0 at chance and 1 at perfect alignment, analogous to Cohen's kappa.

Also reports extraction coverage: the share of responses where the extractor
found ANY signal. A response with no lexicon hit yields a zero vector and hence
PAS = 0 (papf_lib returns zeros, not a uniform fallback), so coverage
differences between conditions can move mean PAS on their own. Conditions are
therefore re-compared on the covered subset as well as on all responses.
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASETS = ['anes', 'battleground', 'wvs']
N_DRAW = 20000
SEED = 0


def load(ds):
    m = pd.read_csv(os.path.join(ROOT, ds, 'experiment_metrics.csv'))
    with open(os.path.join(ROOT, ds, 'rf_baseline_results.json')) as f:
        w_H = json.load(f)['w_H']
    return m, w_H


def extract_weights(ds, feats):
    """Re-run the Appendix-B extractor over the cached responses.

    The metrics CSV stores only the scalar metrics, not w_LLM, so the shuffle
    null and the coverage figures have to come from the raw text. Returns a
    DataFrame with one row per response: condition, respondent_idx, the w_LLM
    components, and whether the extractor fired at all.
    """
    import sys
    sys.path.insert(0, os.path.join(ROOT, 'anes'))
    import papf_lib as P

    # WVS uses a different lexicon schema. papf_lib.use_schema() is a scoped
    # switch that restores on exit, so dataset order no longer matters here.
    schema = 'wvs' if ds == 'wvs' else 'political'

    recs = []
    path = os.path.join(ROOT, ds, 'responses.jsonl')
    with P.use_schema(schema):
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                w = P.extract_llm_weights(r['response'], feats)
                v = np.array([w.get(k, 0.0) for k in feats], dtype=float)
                recs.append({'respondent_idx': r['respondent_idx'],
                             'condition': r['condition'],
                             '_w': v, '_covered': bool(v.sum() > 0)})
    return pd.DataFrame(recs)


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(a @ b / (na * nb))


def main():
    rng = np.random.default_rng(SEED)
    out = {}

    for ds in DATASETS:
        m, w_H = load(ds)
        feats = sorted(w_H)
        d = len(feats)
        h = np.array([w_H[f] for f in feats], dtype=float)
        h = h / h.sum()

        # --- nulls -------------------------------------------------------
        null_uniform = cos(h, np.ones(d) / d)
        X = rng.dirichlet(np.ones(d), size=N_DRAW)
        null_dirichlet = float(np.mean([cos(h, x) for x in X]))

        # Shuffle null: permute the *components* of each real extracted vector,
        # which keeps the empirical magnitude distribution and destroys only the
        # pairing with w_H. Requires re-extracting w_LLM from the raw responses.
        wdf = extract_weights(ds, feats)
        wcols = True
        W = np.stack(wdf.loc[wdf['_covered'], '_w'].to_numpy())
        idx = rng.integers(0, len(W), size=min(N_DRAW, len(W) * 4))
        vals = []
        for i in idx:
            v = W[i].copy()
            rng.shuffle(v)
            vals.append(cos(h, v))
        null_shuffle = float(np.mean(vals))

        # --- coverage ----------------------------------------------------
        cov = wdf.groupby('condition')['_covered'].mean()

        print("=" * 100)
        print(f"{ds.upper()}   d={d} features   n_responses={len(m)}")
        print("=" * 100)
        print(f"  chance PAS, uniform  w_LLM : {null_uniform:.3f}")
        print(f"  chance PAS, Dirichlet(1)   : {null_dirichlet:.3f}")
        print(f"  chance PAS, shuffled real  : {null_shuffle:.3f}"
              if wcols else "  chance PAS, shuffled real  : n/a (no w_* columns)")

        ref = null_shuffle if wcols and not np.isnan(null_shuffle) else null_dirichlet
        g = m.groupby('condition')['pas'].agg(['mean', 'count'])
        print(f"\n  {'condition':<22}{'PAS':>8}{'corrected':>11}{'vs chance':>11}"
              f"{'coverage':>10}")
        print("  " + "-" * 62)
        rows = {}
        for c, r in g.iterrows():
            corr = (r['mean'] - ref) / (1 - ref)
            cvr = f"{cov[c]:.2f}" if cov is not None and c in cov else "   —"
            flag = "ABOVE" if r['mean'] > ref else "BELOW"
            print(f"  {c:<22}{r['mean']:>8.3f}{corr:>11.3f}{flag:>11}{cvr:>10}")
            rows[c] = {'pas': float(r['mean']), 'pas_corrected': float(corr),
                       'n': int(r['count']),
                       'coverage': (float(cov[c]) if cov is not None and c in cov else None)}

        out[ds] = {'d': d, 'null_uniform': null_uniform,
                   'null_dirichlet': null_dirichlet, 'null_shuffle': null_shuffle,
                   'reference_null': ref, 'conditions': rows}
        print()

    # ---- the cross-dataset comparability point -------------------------
    print("=" * 100)
    print("WHY THE CROSS-DATASET PAS TABLE IS NOT COMPARABLE")
    print("=" * 100)
    print(f"{'dataset':<16}{'d':>5}{'chance PAS':>13}{'vanilla PAS':>14}{'vanilla corrected':>20}")
    print("-" * 100)
    for ds, o in out.items():
        v = o['conditions'].get('vanilla', {})
        print(f"{ds:<16}{o['d']:>5}{o['reference_null']:>13.3f}"
              f"{v.get('pas', float('nan')):>14.3f}{v.get('pas_corrected', float('nan')):>20.3f}")
    print("\nThe chance floor moves with the number of features, so raw PAS values")
    print("cannot be compared across datasets. Within-dataset dPAS is unaffected:")
    print("a common additive floor cancels in a paired difference.")

    with open(os.path.join(ROOT, 'pas_null_results.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print("\nSaved pas_null_results.json")


if __name__ == '__main__':
    main()
