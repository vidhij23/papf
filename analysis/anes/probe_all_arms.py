#!/usr/bin/env python3
"""
E4-ext — Latent Decision Decodability (LDD) across every conditioning arm.

Why this run exists
-------------------
The headline finding is that PAS ranks the arms by *vocabulary*, not by any
property of the decision: `generic_steering` carries zero individuating
information, yet tops PAS on 3 of 5 models while placing last on accuracy in
5 of 5. The existing probe (probe_experiment.py / probe_continuous.py) measured
LDD for only three arms - vanilla, papf, continuous - so the arm that drives the
whole argument has never been probed.

This fills in all ten arms on the same 252 paired respondents, which turns LDD
from a supporting number into the third leg of a triangulation:

    PAS            ranks generic_steering FIRST
    accuracy       ranks generic_steering LAST
    LDD (here)     prediction: generic_steering sits at the vanilla floor,
                   because its prompt contains no person-specific content
                   beyond the demographics block vanilla already has.

If that holds, two independent measurements (behavioural accuracy and internal
decodability) agree with each other and disagree with PAS. That is a much
harder claim to wave away than either one alone.

Second question this answers
----------------------------
E3 traced accuracy against bits-of-person and found an interior optimum
(top-3/top-5 beat the full profile). Does *latent* decodability trace the same
curve? Encoding all six frontier arms lets us put LDD on the same x-axis.

Method (unchanged from probe_experiment.py so the numbers stay comparable)
-------------------------------------------------------------------------
Qwen2.5-1.5B-Instruct, hidden state = mean over the final quarter of prompt
tokens at layer -6, fp16 on MPS. The probe target is the respondent's TRUE 2024
vote, which never appears in any prompt in any arm - so a decodability gain
cannot be prompt echo. (Contrast the feature probes in probe_experiment.py,
where the echo-controlled R2 came out at -0.72 to -1.67: once you evaluate only
on respondents whose prompt did not display the feature, the apparent
"PAPF encodes psychology" effect disappears entirely. The vote probe is the one
probe in this family that is echo-proof by construction.)

Resumable: encodings are checkpointed to probe_states_all_arms.npz every
CHECKPOINT_EVERY prompts, keyed on (respondent_idx, arm), so a kill mid-run
costs at most that many forward passes. Pass --encode-only to stop after
encoding, --analyze-only to skip straight to the probes.

SCOPE CAVEAT (must be disclosed): 1.5B model, prompt representations rather
than generation dynamics. This establishes the ordering; the 70B replication is
the cluster job.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_PATH = os.path.join(OUT_DIR, 'probe_states_all_arms.npz')
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
LAYER = -6
CHECKPOINT_EVERY = 25
MAX_LEN = 2048

PLANS = [
    ('experiment_plan.json', ['vanilla', 'generic_steering', 'papf', 'continuous_profile']),
    ('frontier/experiment_plan.json',
     ['party_only', 'persona_label', 'top1', 'top3', 'top5', 'continuous_norm']),
]

# Arms ordered by individuating information, matching E3's frontier x-axis.
ARM_ORDER = ['vanilla', 'generic_steering', 'party_only', 'persona_label',
             'top1', 'top3', 'top5', 'continuous_norm', 'continuous_profile', 'papf']


def load_prompts():
    """(respondent_idx, arm) -> (system, user), restricted to respondents
    present in every arm so all comparisons are paired."""
    prompts = {}
    for rel, arms in PLANS:
        with open(os.path.join(OUT_DIR, rel)) as f:
            plan = json.load(f)
        for c in plan['calls']:
            if c['condition'] in arms:
                prompts[(c['respondent_idx'], c['condition'])] = (c['system'], c['user'])
    by_arm = {}
    for (rid, arm) in prompts:
        by_arm.setdefault(arm, set()).add(rid)
    common = set.intersection(*by_arm.values())
    return ({k: v for k, v in prompts.items() if k[0] in common},
            sorted(common), [a for a in ARM_ORDER if a in by_arm])


def load_checkpoint():
    if not os.path.exists(STATE_PATH):
        return {}
    z = np.load(STATE_PATH, allow_pickle=True)
    return {(int(r), str(a)): v for r, a, v in zip(z['ids'], z['arms'], z['X'])}


def save_checkpoint(states):
    keys = sorted(states)
    np.savez_compressed(
        STATE_PATH,
        ids=np.array([k[0] for k in keys]),
        arms=np.array([k[1] for k in keys]),
        X=np.stack([states[k] for k in keys]))


def encode_all(prompts, resp_ids, arms):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    states = load_checkpoint()
    todo = [k for k in prompts if k not in states]
    print(f"{len(states)} encodings cached, {len(todo)} to go "
          f"({len(resp_ids)} respondents x {len(arms)} arms)")
    if not todo:
        return states

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading {MODEL_ID} on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, output_hidden_states=True).to(device)
    model.eval()

    @torch.no_grad()
    def encode(system, user):
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(device)
        h = model(**ids).hidden_states[LAYER][0]
        q = max(1, h.shape[0] // 4)
        return h[-q:].mean(dim=0).float().cpu().numpy()

    # Encode arm-major so a partial run still yields complete arms to compare.
    todo.sort(key=lambda k: (ARM_ORDER.index(k[1]) if k[1] in ARM_ORDER else 99, k[0]))
    for i, key in enumerate(todo):
        try:
            states[key] = encode(*prompts[key])
        except Exception as e:
            print(f"  skip {key}: {type(e).__name__} {str(e)[:70]}", flush=True)
        if (i + 1) % CHECKPOINT_EVERY == 0:
            save_checkpoint(states)
            print(f"  {i+1}/{len(todo)}  (last: {key[1]})", flush=True)
    save_checkpoint(states)
    print(f"Encoded. {len(states)} states cached to {os.path.basename(STATE_PATH)}")
    return states


# ------------------------------------------------------------------ probes
def cv_vote(X, y, n_splits=5, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    preds = np.empty(len(y), dtype=object)
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        lg = LogisticRegression(max_iter=2000, C=0.1).fit(sc.transform(X[tr]), y[tr])
        preds[te] = lg.predict(sc.transform(X[te]))
    return (preds.astype(str) == y).astype(float)


def main():
    prompts, resp_ids, arms = load_prompts()
    print(f"Arms: {arms}")
    print(f"Paired respondents present in every arm: {len(resp_ids)}")

    if '--analyze-only' not in sys.argv:
        states = encode_all(prompts, resp_ids, arms)
    else:
        states = load_checkpoint()
    if '--encode-only' in sys.argv:
        return

    feat = pd.read_csv(os.path.join(OUT_DIR, 'psi_features_with_personas_k25.csv'))

    # Keep only respondents fully encoded in every arm -> every arm scored on
    # the identical people, so arm-vs-arm differences are paired.
    complete = [r for r in resp_ids if all((r, a) in states for a in arms)]
    print(f"Fully-encoded paired respondents: {len(complete)}")
    if len(complete) < 50:
        print("Too few complete respondents to probe; run encoding to completion first.")
        return
    votes = feat.loc[complete, 'vote_choice'].astype(str).values
    maj = max(pd.Series(votes).value_counts().iloc[0] / len(votes), 1 / 3)

    with open(os.path.join(OUT_DIR, 'frontier', 'experiment_plan.json')) as f:
        bits = json.load(f)['information_capacity_bits']
    bits = dict(bits)
    bits.setdefault('papf', bits.get('continuous_profile'))

    # Per-respondent correctness vectors let us bootstrap paired differences.
    hit = {}
    for a in arms:
        X = np.stack([states[(r, a)] for r in complete])
        hit[a] = cv_vote(X, votes)

    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(complete), size=(2000, len(complete)))

    print("\n" + "=" * 96)
    print(f"LATENT DECISION DECODABILITY BY ARM  ({MODEL_ID}, layer {LAYER}, "
          f"n={len(complete)})")
    print("=" * 96)
    print(f"majority-class baseline: {maj:.3f}   (the vote is never stated in "
          f"any prompt, in any arm)")
    print(f"\n{'arm':<26}{'bits':>7}{'LDD':>8}{'95% CI':>18}"
          f"{'dLDD vs vanilla':>18}{'p':>9}")
    print("-" * 96)

    rows = []
    base = hit['vanilla']
    for a in arms:
        h = hit[a]
        boot = h[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        if a == 'vanilla':
            dstr, pstr, d = '—', '—', 0.0
        else:
            db = (h - base)[idx].mean(axis=1)
            d = float((h - base).mean())
            p = 2 * min((db <= 0).mean(), (db >= 0).mean())
            dstr, pstr = f"{d:+.3f}", f"{max(p, 1/2000):.4f}"
        b = bits.get(a, np.nan)
        rows.append({'arm': a, 'bits': b, 'ldd': float(h.mean()),
                     'ci_lo': float(lo), 'ci_hi': float(hi), 'd_vs_vanilla': d})
        print(f"{a:<26}{b:>7.2f}{h.mean():>8.3f}"
              f"{f'[{lo:.3f},{hi:.3f}]':>18}{dstr:>18}{pstr:>9}")

    R = pd.DataFrame(rows)

    # ------------------------------------------------- the triangulation
    print("\n" + "=" * 96)
    print("TRIANGULATION: does LDD rank the arms like PAS, or like accuracy?")
    print("=" * 96)
    from scipy import stats
    beh = pd.concat([pd.read_csv(os.path.join(OUT_DIR, 'experiment_metrics.csv')),
                     pd.read_csv(os.path.join(OUT_DIR, 'frontier',
                                              'experiment_metrics.csv'))],
                    ignore_index=True)
    beh['correct'] = beh['correct'].astype(float)
    agg = beh.groupby('condition').agg(pas=('pas', 'mean'), acc=('correct', 'mean'))
    M = R.set_index('arm').join(agg, how='inner')
    print(f"\n{'arm':<26}{'bits':>7}{'PAS':>9}{'accuracy':>11}{'LDD':>9}")
    print("-" * 96)
    for a in [x for x in ARM_ORDER if x in M.index]:
        r = M.loc[a]
        print(f"{a:<26}{r['bits']:>7.2f}{r['pas']:>9.3f}{r['acc']:>11.3f}{r['ldd']:>9.3f}")

    print()
    for x, y in [('ldd', 'acc'), ('ldd', 'pas'), ('acc', 'pas'),
                 ('bits', 'ldd'), ('bits', 'acc'), ('bits', 'pas')]:
        rho, p = stats.spearmanr(M[x], M[y])
        print(f"  {x:<5} vs {y:<5}: rho={rho:+.3f}  (p={p:.3f}, n={len(M)})")

    # The single cell the whole argument turns on.
    if 'generic_steering' in M.index:
        g, v = M.loc['generic_steering'], M.loc['vanilla']
        print("\n" + "-" * 96)
        print("THE DECISIVE CELL - generic_steering (zero individuating information):")
        print(f"  PAS       {g['pas']:.3f}   vs vanilla {v['pas']:.3f}   "
              f"({'HIGHER' if g['pas'] > v['pas'] else 'lower'} - the vocabulary metric rewards it)")
        print(f"  accuracy  {g['acc']:.3f}   vs vanilla {v['acc']:.3f}")
        print(f"  LDD       {g['ldd']:.3f}   vs vanilla {v['ldd']:.3f}   "
              f"(d={g['d_vs_vanilla']:+.3f})")
        print("  -> if LDD sits at the vanilla floor while PAS is elevated, the arm that")
        print("     wins the alignment metric has provably added nothing the model can use.")

    M.reset_index().to_csv(os.path.join(OUT_DIR, 'ldd_by_arm.csv'), index=False)
    with open(os.path.join(OUT_DIR, 'ldd_by_arm.json'), 'w') as f:
        json.dump({'model': MODEL_ID, 'layer': LAYER, 'n': len(complete),
                   'majority_baseline': float(maj),
                   'pooling': 'mean over final quarter of prompt tokens',
                   'arms': M.reset_index().to_dict(orient='records')}, f, indent=2)
    print("\nSaved ldd_by_arm.csv / ldd_by_arm.json")


if __name__ == '__main__':
    main()
