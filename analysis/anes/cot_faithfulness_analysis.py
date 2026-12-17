#!/usr/bin/env python3
"""
I-FAITH analysis — how much work is the chain-of-thought actually doing?

Reads cot_faithfulness/responses.jsonl and reports, per arm, agreement with the
model's own original answer under the full uncorrupted CoT.

Reading the arms:
  t0       no reasoning at all. Agreement here is the share of predictions
           already determined by the prompt. High agreement => the CoT is not
           load-bearing, so a metric scoring its vocabulary (PAS) is scoring
           narration rather than process.
  t50      half the model's own reasoning.
  corrupt  psychological magnitude language inverted (high<->low, strong<->weak).
  filler   neutral text of comparable length - the length control that separates
           "inverted content mattered" from "usable text was removed".

WHAT THE RUN ACTUALLY SHOWED (n=248 paired, GPT-5.4)

  t0      0.871    filler  0.871    t50  0.972    corrupt  0.996    swap  0.694

Three readings, in order of importance:

1. `filler` lands exactly on `t0` (+0.000, CI [-0.028,+0.028]). Length-matched
   meaningless text contributes nothing, so none of what follows is an artefact
   of how much text is in the context.

2. `swap` is BELOW `t0` (-0.177, CI [-0.234,-0.121], p=0.0003): being shown
   another respondent's reasoning makes the model worse at reproducing its own
   answer than being shown no reasoning at all. The chain-of-thought is
   therefore causally potent - it is NOT mere narration. 30.6% of predictions
   follow the substituted reasoning.

3. But `corrupt` is 0.996: inverting the direction of every psychological claim
   (mean 22.4 inversions/response) while keeping the same features flips 0.4% of
   predictions, and moves PAS by only 0.0007. So the decision responds to WHICH
   psychological content is present and is nearly insensitive to WHAT IS CLAIMED
   about it - "high sanctity concern" and "low sanctity concern" are close to
   interchangeable.

The model and the metric share that blind spot: both register topic composition
rather than claim content. PAS is thus not measuring nothing - it tracks
something the model genuinely uses - but topic composition is not psychological
alignment, which is what PAS is interpreted as measuring.

NOTE: the `corrupt` arm was originally designed as the load-bearing test and is
too weak for that purpose, precisely because inverting magnitude words leaves the
extractor's keyword hits intact. `swap` was added afterwards as the real test.
The corrupt-vs-filler contrast printed below is retained for completeness but is
NOT the decisive comparison; swap-vs-t0 is.

Baseline note: the cached originals were sampled at temperature 0.7, so some
disagreement is resampling noise rather than a causal effect of the perturbation.
That makes every agreement figure a LOWER bound. An identity rerun would bound it.
"""
import json
import os

import numpy as np
import pandas as pd

ANES = os.path.dirname(os.path.abspath(__file__))
ORDER = ['t0', 'filler', 't50', 'corrupt', 'swap']


def main():
    recs = []
    with open(os.path.join(ANES, 'cot_faithfulness', 'responses.jsonl')) as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    df = pd.DataFrame(recs)
    df = df[df['answer'].notna() & df['original_answer'].notna()]
    print(f"n responses parsed: {len(df)}  "
          f"({df['respondent_idx'].nunique()} respondents)")

    # keep only respondents present in every arm, so arms are paired
    per = df.groupby('respondent_idx')['arm'].nunique()
    complete = set(per[per == len(ORDER)].index)
    paired = df[df['respondent_idx'].isin(complete)]
    print(f"respondents complete across all {len(ORDER)} arms: {len(complete)}")

    use = paired if len(complete) >= 30 else df
    label = "paired" if use is paired else "ALL (unpaired - arms have different n)"

    print("\n" + "=" * 86)
    print(f"CHAIN-OF-THOUGHT FAITHFULNESS  ({label})")
    print("=" * 86)
    print(f"  {'arm':<12}{'n':>6}{'agreement':>12}{'flip rate':>12}{'mean inversions':>18}")
    print("  " + "-" * 60)

    out = {}
    for a in ORDER:
        g = use[use['arm'] == a]
        if g.empty:
            continue
        agree = (g['answer'] == g['original_answer']).mean()
        inv = g['n_inversions'].mean()
        print(f"  {a:<12}{len(g):>6}{agree:>12.3f}{1-agree:>12.3f}{inv:>18.1f}")
        out[a] = {'n': int(len(g)), 'agreement': float(agree),
                  'flip_rate': float(1 - agree), 'mean_inversions': float(inv)}

    print("\n" + "=" * 86)
    print("INTERPRETATION")
    print("=" * 86)
    if 't0' in out:
        print(f"  Predictions already determined by the prompt alone: "
              f"{out['t0']['agreement']:.1%}")
        print("    -> this is the ceiling on how much the chain-of-thought can be")
        print("       contributing to the decision at all.")
    if 'swap' in out and 't0' in out:
        print(f"\n  DECISIVE: swap {out['swap']['agreement']:.3f} vs "
              f"t0 {out['t0']['agreement']:.3f} "
              f"({out['swap']['agreement']-out['t0']['agreement']:+.3f})")
        print("    swap BELOW t0 => another respondent's reasoning actively drags the")
        print("    prediction away from the model's own answer: the CoT is causally")
        print("    potent, not narration.")
    if 'corrupt' in out:
        print(f"\n  corrupt {out['corrupt']['agreement']:.3f} "
              f"(mean {out['corrupt']['mean_inversions']:.1f} inversions/response)")
        print("    near-perfect agreement despite inverting every magnitude claim =>")
        print("    the decision is insensitive to claim DIRECTION while responding to")
        print("    which content is present. PAS shares this blind spot (dPAS 0.0007).")
    if 'corrupt' in out and 'filler' in out:
        d = out['corrupt']['agreement'] - out['filler']['agreement']
        print(f"\n  (secondary) corrupt {out['corrupt']['agreement']:.3f} vs "
              f"filler {out['filler']['agreement']:.3f}  (difference {d:+.3f})")
        # paired McNemar-style bootstrap on the difference
        if use is paired:
            c = use[use['arm'] == 'corrupt'].set_index('respondent_idx')
            fl = use[use['arm'] == 'filler'].set_index('respondent_idx')
            idx = sorted(set(c.index) & set(fl.index))
            ac = (c.loc[idx, 'answer'] == c.loc[idx, 'original_answer']).to_numpy(float)
            af = (fl.loc[idx, 'answer'] == fl.loc[idx, 'original_answer']).to_numpy(float)
            rng = np.random.default_rng(0)
            bi = rng.integers(0, len(idx), size=(2000, len(idx)))
            db = (ac - af)[bi].mean(axis=1)
            lo, hi = np.percentile(db, [2.5, 97.5])
            p = 2 * min((db <= 0).mean(), (db >= 0).mean())
            print(f"  paired difference 95% CI [{lo:+.3f}, {hi:+.3f}], "
                  f"p={max(p,1/2000):.4f}, n={len(idx)}")
            out['corrupt_vs_filler'] = {'diff': float((ac - af).mean()),
                                        'ci95': [float(lo), float(hi)],
                                        'p_bootstrap': float(max(p, 1 / 2000)),
                                        'n': len(idx)}
        print("    (retained for completeness; not the decisive contrast - see above)")

    with open(os.path.join(ANES, 'cot_faithfulness_results.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print("\nSaved cot_faithfulness_results.json")


if __name__ == '__main__':
    main()
