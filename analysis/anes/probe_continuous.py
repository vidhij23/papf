#!/usr/bin/env python3
"""
Control: is the vote-probe gain under PAPF due to
steering, or merely to the prompt carrying more decision-relevant information?

Encode the continuous_profile prompts (full psychological profile, NO steering,
NO persona) with the same model/layer/pooling, and run the same 3-seed
vote-decoding probe on all three conditions.
"""
import json
import os
import sys
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
LAYER = -6
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

d = np.load(os.path.join(OUT_DIR, 'probe_states.npz'))
Xv, Xp, ids = d['Xv'], d['Xp'], list(d['ids'])

with open(os.path.join(OUT_DIR, 'experiment_plan.json')) as f:
    plan = json.load(f)
cont = {c['respondent_idx']: c for c in plan['calls'] if c['condition'] == 'continuous_profile'}

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, output_hidden_states=True).to(DEVICE)
model.eval()


@torch.no_grad()
def encode(system, user):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    t = tok(text, return_tensors="pt", truncation=True, max_length=2048).to(DEVICE)
    h = model(**t).hidden_states[LAYER][0]
    q = max(1, h.shape[0] // 4)
    return h[-q:].mean(dim=0).float().cpu().numpy()


CKPT = os.path.join(OUT_DIR, 'probe_states_continuous_partial.npz')
done_states, done_ids = [], []
if os.path.exists(CKPT):
    ck = np.load(CKPT)
    done_states = [x for x in ck['Xc']]
    done_ids = list(ck['ids'])
    print(f"Resuming: {len(done_ids)} already encoded")

for i, rid in enumerate(ids):
    if rid in done_ids:
        continue
    done_states.append(encode(cont[rid]['system'], cont[rid]['user']))
    done_ids.append(rid)
    if len(done_ids) % 10 == 0 and DEVICE == "mps":
        torch.mps.empty_cache()
    if len(done_ids) % 25 == 0:
        np.savez_compressed(CKPT, Xc=np.stack(done_states), ids=np.array(done_ids))
        print(f"  encoded {len(done_ids)}/{len(ids)} (checkpointed)", flush=True)
    if '--chunk' in sys.argv and len(done_ids) % 75 == 0:
        np.savez_compressed(CKPT, Xc=np.stack(done_states), ids=np.array(done_ids))
        print(f"CHUNK DONE at {len(done_ids)}/{len(ids)} — rerun to continue", flush=True)
        sys.exit(0)

order = {rid: k for k, rid in enumerate(done_ids)}
Xc = np.stack(done_states)[[order[r] for r in ids]]
np.savez_compressed(os.path.join(OUT_DIR, 'probe_states_continuous.npz'), Xc=Xc, ids=np.array(ids))

feat_df = pd.read_csv(os.path.join(OUT_DIR, 'psi_features_with_personas_k25.csv'))
votes = feat_df.loc[ids, 'vote_choice'].values


def cv_vote_correct(X, y, seed):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    preds = np.empty(len(y), dtype=object)
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        lg = LogisticRegression(max_iter=2000, C=0.1).fit(sc.transform(X[tr]), y[tr])
        preds[te] = lg.predict(sc.transform(X[te]))
    return preds.astype(str) == y


rng = np.random.default_rng(0)
corr = {}
for name, X in [('vanilla', Xv), ('papf', Xp), ('continuous', Xc)]:
    corr[name] = np.mean([cv_vote_correct(X, votes, s) for s in range(3)], axis=0)
    print(f"{name:<12} vote-probe acc (3-seed): {corr[name].mean():.3f}")

out = {'model': MODEL_ID, 'layer': LAYER, 'n': len(ids),
       'acc': {k: float(v.mean()) for k, v in corr.items()}, 'pairs': {}}
for a, b in [('papf', 'vanilla'), ('continuous', 'vanilla'), ('papf', 'continuous')]:
    diff = corr[a] - corr[b]
    boot = np.array([rng.choice(diff, len(diff), replace=True).mean() for _ in range(5000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    out['pairs'][f'{a}_vs_{b}'] = {'diff': float(diff.mean()), 'ci95': [float(lo), float(hi)],
                                   'p_bootstrap': float(max(p, 1/5000))}
    print(f"{a} vs {b}: diff={diff.mean():+.3f}  CI[{lo:+.3f},{hi:+.3f}]  p~{p:.4f}")

with open(os.path.join(OUT_DIR, 'probe_continuous_results.json'), 'w') as f:
    json.dump(out, f, indent=2)
print("Saved probe_continuous_results.json")
