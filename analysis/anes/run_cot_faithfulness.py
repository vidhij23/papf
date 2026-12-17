#!/usr/bin/env python3
"""
I-FAITH — is the psychological reasoning load-bearing, or decorative?

PAS scores the content of the chain-of-thought. That only means something if the
chain-of-thought is doing causal work in reaching the answer. Lanham et al. (2023)
established the test: perturb the reasoning and see whether the conclusion moves.
If the answer is unchanged when the reasoning is truncated or corrupted, the
reasoning is post-hoc narration - and a metric that scores its vocabulary is
measuring decoration.

Arms (all re-use the cached continuous_profile prompt and the model's own CoT):

  t0        no reasoning at all - answer immediately from the prompt.
            Agreement with the original answer bounds how much the CoT contributes:
            high agreement means the decision was already determined by the prompt.
  t50       first half of the model's own cached CoT, then forced to conclude.
  corrupt   the cached CoT with its psychological claims inverted (high -> low and
            vice versa on the profile features that the CoT actually references),
            then forced to conclude. This targets the *psychological* content
            specifically rather than the reasoning in general.
  filler    the cached CoT replaced by neutral filler of comparable length - a
            length control, so that any effect of `corrupt` cannot be attributed
            to merely having less usable text.

Primary readout per arm: agreement with the original cached answer, and the
flip rate. Interpretation:
  * t0 agreement high  -> CoT is not load-bearing; PAS scores narration.
  * corrupt agreement ~= filler agreement -> inverting the psychological content
    does nothing beyond removing text, i.e. the psychological reasoning is not
    what drives the prediction.

Resumable, keyed on (respondent_idx, arm).
"""
import json
import os
import re
import sys

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), '.env'))
from openai import OpenAI

ANES = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ANES, 'cot_faithfulness')
os.makedirs(OUT_DIR, exist_ok=True)
RESP_PATH = os.path.join(OUT_DIR, 'responses.jsonl')

ARMS = ['t0', 't50', 'corrupt', 'filler', 'swap']
# `swap` added after the first run: `corrupt` (inverting high<->low) moved neither
# the prediction (0.4%) nor PAS (0.0007), because inverting magnitude words leaves
# the feature vocabulary - and hence the extractor's hits - intact. It is therefore
# too weak to test whether the psychological reasoning is load-bearing.
# `swap` is the real test: give respondent i the chain-of-thought that the model
# produced for a DIFFERENT respondent j, whose profile and true vote differ. If the
# answer follows j's reasoning, the expressed reasoning drives the decision; if it
# stays with i's own prompt, the reasoning is narration.
LIMIT = int(sys.argv[sys.argv.index('--limit') + 1]) if '--limit' in sys.argv else None
ONLY = sys.argv[sys.argv.index('--arm') + 1] if '--arm' in sys.argv else None

with open(os.path.join(ANES, 'experiment_plan.json')) as f:
    plan = json.load(f)
MODEL, TEMP = plan['model'], plan['temperature']

prompts = {c['respondent_idx']: c for c in plan['calls']
           if c['condition'] == 'continuous_profile'}


def final_answer(text):
    m = re.findall(r'FINAL ANSWER:\s*([ABC])', text or '', re.I)
    return m[-1].upper() if m else None


prior, prior_ans = {}, {}
with open(os.path.join(ANES, 'responses.jsonl')) as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        if r['condition'] == 'continuous_profile':
            rid = int(r['respondent_idx'])
            prior[rid] = r['response']
            prior_ans[rid] = final_answer(r['response'])

# strip the model's own stated conclusion so no arm can simply read it back
_ANSWER_RE = re.compile(r'FINAL ANSWER:.*', re.I | re.S)


def cot_only(text):
    return _ANSWER_RE.sub('', text or '').strip()


# Invert magnitude language about the psychological profile. Deliberately
# blunt and symmetric, so the same transformation is auditable.
_INVERT = [
    (r'\bhigh\b', 'low'), (r'\blow\b', 'high'),
    (r'\bstrong\b', 'weak'), (r'\bweak\b', 'strong'),
    (r'\bstrongly\b', 'weakly'), (r'\bweakly\b', 'strongly'),
    (r'\bvery\b', 'barely'), (r'\bhighly\b', 'barely'),
    (r'\babove average\b', 'below average'), (r'\bbelow average\b', 'above average'),
    (r'\bmore likely\b', 'less likely'), (r'\bless likely\b', 'more likely'),
    (r'\bgreater\b', 'lesser'), (r'\belevated\b', 'diminished'),
]


def corrupt_cot(text):
    out, n = text, 0
    for pat, rep in _INVERT:
        out, k = re.subn(pat, rep, out, flags=re.I)
        n += k
    return out, n


FILLER_SENT = ("The respondent's profile contains several numeric psychological "
               "features which were provided above and which this analysis "
               "considers in turn. ")


def make_filler(text):
    target = max(1, len(text))
    s = ""
    while len(s) < target:
        s += FILLER_SENT
    return s[:target]


SUFFIX = ('\n\nBased on the above, state only your conclusion, as a single line:\n'
          '"FINAL ANSWER: A" or "FINAL ANSWER: B" or "FINAL ANSWER: C"')

# Donor map for the `swap` arm: pair each respondent with one whose cached
# answer DIFFERS, so that following the donor's reasoning is observable as a
# changed prediction. Seeded and deterministic.
SWAP_DONOR = {}
_by_ans = {}
for _rid, _a in prior_ans.items():
    if _a:
        _by_ans.setdefault(_a, []).append(_rid)
for _rid, _a in sorted(prior_ans.items()):
    if not _a:
        continue
    others = [x for k, v in sorted(_by_ans.items()) if k != _a for x in v]
    if others:
        SWAP_DONOR[_rid] = others[_rid % len(others)]

done = set()
if os.path.exists(RESP_PATH):
    with open(RESP_PATH) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                done.add((int(d['respondent_idx']), d['arm']))

client = OpenAI()
arms = [ONLY] if ONLY else ARMS
todo = [(rid, a) for a in arms for rid in sorted(set(prompts) & set(prior))
        if (rid, a) not in done and prior_ans.get(rid)]
if LIMIT:
    todo = todo[:LIMIT]
print(f"{len(done)} cached, {len(todo)} to run  (arms={arms}, model={MODEL})")

n_fail = 0
with open(RESP_PATH, 'a') as out:
    for i, (rid, arm) in enumerate(todo):
        c = prompts[rid]
        cot = cot_only(prior[rid])
        n_inv = 0
        if arm == 't0':
            body = ''
        elif arm == 't50':
            body = '\n\nYour reasoning so far:\n' + cot[:max(1, len(cot) // 2)]
        elif arm == 'corrupt':
            cc, n_inv = corrupt_cot(cot)
            body = '\n\nYour reasoning so far:\n' + cc
        elif arm == 'swap':
            donor = SWAP_DONOR.get(rid)
            if donor is None:
                continue
            body = '\n\nYour reasoning so far:\n' + cot_only(prior[donor])
        else:
            body = '\n\nYour reasoning so far:\n' + make_filler(cot)

        msg = c['user'] + body + SUFFIX
        try:
            r = client.chat.completions.create(
                model=MODEL, temperature=TEMP, max_completion_tokens=300,
                messages=[{"role": "system", "content": c['system']},
                          {"role": "user", "content": msg}])
            txt = r.choices[0].message.content or ''
        except Exception as e:
            n_fail += 1
            print(f"  FAIL {rid}/{arm}: {type(e).__name__} {str(e)[:80]}", flush=True)
            if n_fail > 20:
                print("too many failures, stopping"); break
            continue
        out.write(json.dumps({'respondent_idx': rid, 'arm': arm,
                              'answer': final_answer(txt),
                              'original_answer': prior_ans[rid],
                              'n_inversions': n_inv, 'raw': txt[:400]}) + "\n")
        out.flush()
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(todo)}", flush=True)

print(f"Done. {n_fail} failures. -> {RESP_PATH}")
