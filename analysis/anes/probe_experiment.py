#!/usr/bin/env python3
"""
Representation-level probe (ty7o / AC construct-validity ask), scoped to run
locally on Apple Silicon with a small open-weight model.

Question: does PAPF steering change the model's INTERNAL REPRESENTATION of the
respondent's psychological features, or only the generated text?

Design:
- Model: Qwen2.5-1.5B-Instruct (ungated). Hidden state = mean over the final
  quarter of prompt tokens at a mid-late layer (layer index -6), fp16 on MPS.
- For each sampled ANES respondent, encode BOTH the vanilla prompt and the
  PAPF prompt (from experiment_plan.json).
- Probes (all 5-fold CV):
  1. VOTE PROBE (primary): logistic probe hidden state -> respondent's TRUE
     2024 vote. The vote is never stated in any prompt, so decodability gains
     under PAPF cannot be prompt echo: they mean steering moves the internal
     representation toward the human's actual decision.
  2. FEATURE PROBES with echo control: ridge probe -> true feature values,
     evaluated ONLY on respondents whose prompt did NOT display that feature
     in the top-5 profile block (non-echoable subset), vanilla vs PAPF.
  3. Persona-residual control: same probes on PAPF states minus persona-mean
     state (individual variation beyond shared persona text).

SCOPE CAVEAT (must be disclosed): 1.5B model, prompt representations (not
generation dynamics). Demonstrates the methodology; camera-ready should scale
to a 70B-class model on rented GPU.
"""
import json
import os
import re
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
LAYER = -6
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

with open(os.path.join(OUT_DIR, 'experiment_plan.json')) as f:
    plan = json.load(f)

feat_df = pd.read_csv(os.path.join(OUT_DIR, 'psi_features_with_personas_k25.csv'))
PROBE_FEATURES = ['sanctity_foundation', 'care_foundation', 'fairness_foundation',
                  'emotional_reactivity', 'political_identity_strength',
                  'analytical_thinking', 'loss_aversion', 'peer_influence']

calls = {}
for c in plan['calls']:
    if c['condition'] in ('vanilla', 'papf'):
        calls.setdefault(c['respondent_idx'], {})[c['condition']] = c
resp_ids = sorted([k for k, v in calls.items() if len(v) == 2])
print(f"{len(resp_ids)} respondents with both vanilla and papf prompts")

print(f"Loading {MODEL_ID} on {DEVICE}...")
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, output_hidden_states=True).to(DEVICE)
model.eval()


@torch.no_grad()
def encode(system, user):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", truncation=True, max_length=2048).to(DEVICE)
    out = model(**ids)
    h = out.hidden_states[LAYER][0]          # (seq, dim)
    q = max(1, h.shape[0] // 4)
    return h[-q:].mean(dim=0).float().cpu().numpy()


states = {'vanilla': [], 'papf': []}
kept_ids = []
for i, rid in enumerate(resp_ids):
    try:
        v = encode(calls[rid]['vanilla']['system'], calls[rid]['vanilla']['user'])
        p = encode(calls[rid]['papf']['system'], calls[rid]['papf']['user'])
    except Exception as e:
        print(f"  skip {rid}: {type(e).__name__} {str(e)[:80]}")
        continue
    states['vanilla'].append(v)
    states['papf'].append(p)
    kept_ids.append(rid)
    if (i + 1) % 25 == 0:
        print(f"  encoded {i+1}/{len(resp_ids)}", flush=True)

Xv = np.stack(states['vanilla'])
Xp = np.stack(states['papf'])
np.savez_compressed(os.path.join(OUT_DIR, 'probe_states.npz'),
                    Xv=Xv, Xp=Xp, ids=np.array(kept_ids))
print(f"States cached to probe_states.npz: {Xv.shape}")

Y = feat_df.loc[kept_ids, PROBE_FEATURES].values
personas = feat_df.loc[kept_ids, 'persona_id'].values
votes = feat_df.loc[kept_ids, 'vote_choice'].values

# which features were displayed in each respondent's PAPF prompt (echo mask)
shown = np.zeros((len(kept_ids), len(PROBE_FEATURES)), dtype=bool)
for i, rid in enumerate(kept_ids):
    sys_text = calls[rid]['papf']['system']
    for j, f in enumerate(PROBE_FEATURES):
        shown[i, j] = bool(re.search(rf"^\s*- {re.escape(f)}:", sys_text, re.M))

# persona-mean-residual states (controls for shared persona prompt text)
Xp_resid = Xp.copy()
for pid in np.unique(personas):
    m = personas == pid
    Xp_resid[m] -= Xp[m].mean(axis=0)


def cv_ridge(X, y, eval_mask=None, n_splits=5, seed=0):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    preds = np.zeros_like(y, dtype=float)
    for tr, te in kf.split(X):
        sc = StandardScaler().fit(X[tr])
        rg = Ridge(alpha=10.0).fit(sc.transform(X[tr]), y[tr])
        preds[te] = rg.predict(sc.transform(X[te]))
    if eval_mask is not None:
        if eval_mask.sum() < 20 or np.var(y[eval_mask]) < 1e-9:
            return None
        return r2_score(y[eval_mask], preds[eval_mask])
    return r2_score(y, preds)


def cv_vote(X, y, n_splits=5, seed=0):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    preds = np.empty(len(y), dtype=object)
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        lg = LogisticRegression(max_iter=2000, C=0.1).fit(sc.transform(X[tr]), y[tr])
        preds[te] = lg.predict(sc.transform(X[te]))
    return accuracy_score(y, preds.astype(str))


# ---------------------------------------------------------- 1. VOTE PROBE
maj = max(pd.Series(votes).value_counts().iloc[0] / len(votes), 1/3)
acc_v = cv_vote(Xv, votes)
acc_p = cv_vote(Xp, votes)
print(f"\n1. VOTE PROBE (true vote never appears in any prompt)")
print(f"   majority-class baseline: {maj:.3f}")
print(f"   decode from vanilla-prompt states: {acc_v:.3f}")
print(f"   decode from PAPF-prompt states:    {acc_p:.3f}")

# ------------------------------------- 2. FEATURE PROBES with echo control
print(f"\n2. FEATURE PROBES  (echo-controlled R2 = evaluated only where the "
      f"feature was NOT displayed in that respondent's prompt)")
print(f"{'Feature':<28} {'n-hidden':>8} {'R2 vanilla':>11} {'R2 papf':>9} "
      f"{'R2 papf(echo-ctrl)':>19} {'R2 resid':>9}")
print("-" * 92)
results = {}
for j, f in enumerate(PROBE_FEATURES):
    hidden_mask = ~shown[:, j]
    r2v = cv_ridge(Xv, Y[:, j])
    r2p = cv_ridge(Xp, Y[:, j])
    r2p_ctrl = cv_ridge(Xp, Y[:, j], eval_mask=hidden_mask)
    r2r = cv_ridge(Xp_resid, Y[:, j])
    results[f] = {'n_not_shown': int(hidden_mask.sum()),
                  'r2_vanilla': float(r2v), 'r2_papf': float(r2p),
                  'r2_papf_echo_controlled': None if r2p_ctrl is None else float(r2p_ctrl),
                  'r2_papf_persona_residual': float(r2r)}
    ctrl_s = "   n/a" if r2p_ctrl is None else f"{r2p_ctrl:>19.3f}"
    print(f"{f:<28} {hidden_mask.sum():>8d} {r2v:>11.3f} {r2p:>9.3f} {ctrl_s} {r2r:>9.3f}")

with open(os.path.join(OUT_DIR, 'probe_results.json'), 'w') as f:
    json.dump({'model': MODEL_ID, 'layer': LAYER, 'n': len(kept_ids),
               'pooling': 'mean over final quarter of prompt tokens',
               'vote_probe': {'majority_baseline': float(maj),
                              'acc_vanilla': float(acc_v), 'acc_papf': float(acc_p)},
               'feature_probes': results}, f, indent=2)
print("\nSaved probe_results.json")
