#!/usr/bin/env python3
"""
Reconstruct psychological feature vector psi(x_i) for ANES 2024 (Time Series
Study, full post-election release) from raw survey items, per Appendix D.2
of "Mind the Gap" (18-feature political-dataset schema).

NOTE ON DATASET CHOICE: the paper cites "ANES 2024 Pilot (N=1,909)", but the
Pilot study (a pre-election experimental pretest instrument) contains no
moral-foundations-style items, no feeling thermometers, and no classic
authoritarianism/traditionalism/egalitarianism batteries. The full ANES 2024
Time Series Study *does* contain these (the classic 4-item child-rearing
authoritarianism battery, traditional-family-values item, equal-opportunity/
egalitarianism item, aid-to-the-poor spending item, and a full feeling-
thermometer battery) and is used here instead. This is NOT literally the
dataset the paper cites (different N, different release, post- vs
pre-election), and that discrepancy must be disclosed explicitly in any
the accompanying documentation.

NOTE ON MORAL FOUNDATIONS: ANES has no canonical Moral Foundations
Questionnaire (Haidt/Graham). The 5 moral-foundation features below are
constructed as documented proxies from ANES's own classic value batteries,
not the original MFQ-style operationalization implied by the paper's
Appendix D.2. This is flagged per-feature below.
"""
import pandas as pd
import numpy as np
import json
import os

IN_PATH = os.environ.get('ANES_TIMESERIES_CSV', os.path.expanduser('~/Downloads/anes_timeseries_2024_csv_20250808/anes_timeseries_2024_csv_20250808.csv'))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT_DIR, exist_ok=True)

NEEDED_COLS = [
    'V241463',  # education
    'V241600a', 'V241600b', 'V241600c', 'V241600d',  # media sources (mentioned=1); NOTE: V241600e is "none of these", excluded
    'V241104', 'V241108', 'V241039',  # 2020 vote recall, 2016 vote recall, 2024 PRE vote choice
    'V241211', 'V241212',  # predicted winner, close-or-by-a-lot
    'V241221', 'V241222', 'V241223',  # party ID base/strength/lean
    'V241737',  # trust govt in Washington
    'V241156', 'V241157', 'V241158', 'V241164', 'V241165',  # FTs: Harris/Trump/Biden/Vance/Walz
    'V241566x',  # income bracket summary
    'V242025',  # days discussed politics w/ family or friends
    'V241279', 'V241280',  # aid to poor spending + strength
    'V242254',  # equal opportunity (post)
    'V241734',  # curiosity vs good manners
    'V241735',  # obedience vs self-reliance
    'V242259',  # traditional family values (post)
    'V241612',  # senate term knowledge (open numeric)
    'V241031',  # voted in primary
    'V241252',  # guaranteed jobs 7pt (for certainty proxy)
    'V242067',  # POST-election vote choice (main outcome for most of sample)
    'V241458x', 'V241551',  # demographics for prompt template: age, gender
]

df = pd.read_csv(IN_PATH, usecols=lambda c: c in set(NEEDED_COLS) or c == 'version', low_memory=False)
print(f"Loaded {len(df)} respondents, {len(df.columns)} of {len(NEEDED_COLS)} needed columns present")
missing_needed = [c for c in NEEDED_COLS if c not in df.columns]
if missing_needed:
    print("WARNING - columns not found:", missing_needed)


def to_num(col):
    return pd.to_numeric(df[col], errors='coerce')


def clean_neg(series, floor=0):
    # ANES uses negative codes for refused/DK/inapplicable/error
    return series.where(series >= floor, np.nan)


feat = pd.DataFrame(index=df.index)

# Combined 2024 vote choice (POST preferred - full sample; PRE fallback - early
# voters interviewed before Election Day), used consistently below instead of
# reading the PRE-only V241039 column directly (which is -1/Inapplicable for
# the ~95% of respondents who hadn't voted yet at the PRE interview).
vote24_post = clean_neg(to_num('V242067'), floor=1).map({1: 'Harris', 2: 'Trump', 4: 'Other', 5: 'Other', 6: 'Other'})
vote24_pre = clean_neg(to_num('V241039'), floor=1).map({1: 'Harris', 2: 'Trump', 3: 'Other', 4: 'Other', 5: 'Other', 6: 'Other'})
vote24 = vote24_post.combine_first(vote24_pre)

# =============================================================================
# COGNITIVE PROCESSING (4)
# =============================================================================

# 1. analytical_thinking [SOLID] — education (1-16 ANES scale) -> approx years -> /20
EDUC_YEARS = {
    1: 0, 2: 3, 3: 6, 4: 8, 5: 9, 6: 10, 7: 11, 8: 12,
    9: 12, 10: 13, 11: 14, 12: 14, 13: 16, 14: 18, 15: 19, 16: 20,
}
educ = clean_neg(to_num('V241463'), floor=1)
feat['analytical_thinking'] = educ.map(EDUC_YEARS) / 20.0

# 2. information_seeking [SOLID] — count of media sources mentioned (0-4) / 4
# V241600e ("none of these sources") is a REVERSE indicator and is excluded.
media_cols = [f'V241600{c}' for c in 'abcd']
media = pd.DataFrame({c: clean_neg(to_num(c), floor=0) for c in media_cols})
feat['information_seeking'] = media.mean(axis=1)

# 3. cognitive_flexibility [SOLID, past behavior ONLY — no 2024 outcome used]
# 2016 -> 2020 vote switch. Using the current-election vote here would leak
# the RF target into a feature.
def party_2016(v):
    return {1: 'D', 2: 'R', 5: 'O'}.get(v, np.nan)

def party_2020(v):
    return {1: 'D', 2: 'R', 5: 'O'}.get(v, np.nan)

p16 = clean_neg(to_num('V241108'), floor=1).map(party_2016)
p20 = clean_neg(to_num('V241104'), floor=1).map(party_2020)

def flex_score(a, b):
    if pd.isna(a) or pd.isna(b):
        return np.nan
    if a == b:
        return 0.0
    if a in ('D', 'R') and b in ('D', 'R'):
        return 1.0
    return 0.5

feat['cognitive_flexibility'] = [flex_score(a, b) for a, b in zip(p16, p20)]

# 4. motivated_reasoning [PROXY, no 2024 outcome used] — predicted winner
# matches own PARTY IDENTIFICATION (not own vote), weighted by confidence.
pid_dir = clean_neg(to_num('V241221'), floor=0).map({1: 'Harris', 2: 'Trump'})
pid_lean_dir = clean_neg(to_num('V241223'), floor=1).map({3: 'Harris', 1: 'Trump'})  # 1=closer to Rep, 2=neither, 3=closer to Dem
own_side = pid_dir.combine_first(pid_lean_dir)
pred_winner = clean_neg(to_num('V241211'), floor=1).map({1: 'Harris', 2: 'Trump'})
confidence = clean_neg(to_num('V241212'), floor=1)  # 1=close, 2=win by a lot

def motivated_score(own, pred, conf):
    if pd.isna(own) or pd.isna(pred):
        return np.nan
    if own == pred:
        return 1.0 if conf == 2 else (0.67 if conf == 1 else 0.75)
    else:
        return 0.0 if conf == 2 else (0.33 if conf == 1 else 0.25)

feat['motivated_reasoning'] = [motivated_score(o, p, c) for o, p, c in zip(own_side, pred_winner, confidence)]

# =============================================================================
# SOCIAL INFLUENCE (5 of 6 — social_proof has no usable item, excluded)
# =============================================================================

# 5. political_identity_strength [SOLID] — classic 7pt party ID collapsed to strength
pid_base = clean_neg(to_num('V241221'), floor=0)   # 1=Dem, 2=Rep, 3=Ind, 0/5=other
pid_strong = clean_neg(to_num('V241222'), floor=1)  # 1=strong, 2=not very strong
pid_lean = clean_neg(to_num('V241223'), floor=1)     # lean dem/rep for independents

def pid_strength(base, strong, lean):
    if base in (1, 2) and not pd.isna(strong):
        return 1.0 if strong == 1 else 2/3
    if base == 3 and lean in (1, 3):
        return 1/3  # leaners (1=closer to Rep, 3=closer to Dem)
    if base == 3:
        return 0.0  # pure independent ("neither" or no lean recorded)
    return np.nan

feat['political_identity_strength'] = [
    pid_strength(b, s, l) for b, s, l in zip(pid_base, pid_strong, pid_lean)
]

# 6. social_proof — UNAVAILABLE, no item, NOT built.

# 7. authority_deference [SOLID] — trust government in Washington
TRUST_MAP_INV = None  # ANES trust item: 1=always,2=most of time,3=some of time,4=never (reverse for deference)
trust = clean_neg(to_num('V241737'), floor=1)
feat['authority_deference'] = (5 - trust) / 4.0  # higher trust -> higher deference, normalized

# 8. emotional_reactivity [SOLID] — variance across 5 candidate feeling thermometers
ft_cols = ['V241156', 'V241157', 'V241158', 'V241164', 'V241165']
ft = pd.DataFrame({c: clean_neg(to_num(c), floor=0) for c in ft_cols})
ft = ft.where(ft <= 100)  # 0-100 scale; drop out-of-range codes
feat['emotional_reactivity'] = ft.var(axis=1)

# 9. loss_aversion [PROXY] — inverse income bracket (lower income -> higher economic vulnerability)
income = clean_neg(to_num('V241566x'), floor=1)
feat['loss_aversion'] = 1.0 - (income - income.min()) / (income.max() - income.min())

# 10. peer_influence [SOLID] — days discussed politics with family/friends past week, /6
discuss = clean_neg(to_num('V242025'), floor=0)
feat['peer_influence'] = discuss.clip(upper=6) / 6.0

# =============================================================================
# MORAL FOUNDATIONS (5) — ANES classic-battery PROXIES, not canonical MFQ
# =============================================================================

# care_foundation [PROXY] — aid to poor: increase spending = high care
aid_poor = clean_neg(to_num('V241279'), floor=1)  # 1=increase, 2=decrease, 3=same
feat['care_foundation'] = aid_poor.map({1: 1.0, 3: 0.5, 2: 0.0})

# fairness_foundation [PROXY] — equal opportunity agreement (post-election item)
equal_opp = clean_neg(to_num('V242254'), floor=1)  # 1=agree strongly ... 5=disagree strongly
feat['fairness_foundation'] = (5 - equal_opp) / 4.0

# loyalty_foundation [WEAK PROXY] — good manners (conformity) vs curiosity
manners = clean_neg(to_num('V241734'), floor=1)  # 1=curiosity, 2=good manners
feat['loyalty_foundation'] = manners.map({2: 1.0, 1: 0.0})

# authority_foundation [PROXY] — obedience vs self-reliance
obedience = clean_neg(to_num('V241735'), floor=1)  # 1=obedience, 2=self-reliance
feat['authority_foundation'] = obedience.map({1: 1.0, 2: 0.0})

# sanctity_foundation [PROXY] — traditional family values agreement (post-election item)
trad_fam = clean_neg(to_num('V242259'), floor=1)  # 1=agree strongly ... 5=disagree strongly
feat['sanctity_foundation'] = (5 - trad_fam) / 4.0

# =============================================================================
# DOMAIN KNOWLEDGE (3)
# =============================================================================

# 11. political_knowledge [PROXY, single item] — correct senate-term answer (6 years)
senate_term = clean_neg(to_num('V241612'), floor=0)
feat['political_knowledge'] = (senate_term == 6).astype(float)
feat.loc[senate_term.isna(), 'political_knowledge'] = np.nan

# 12. campaign_engagement [SOLID composite] — media count + discussion days + primary vote
primary_vote = clean_neg(to_num('V241031'), floor=1)  # 1=voted Dem primary, 2=voted Rep primary, 3=did not vote
primary_flag = primary_vote.map({1: 1.0, 2: 1.0, 3: 0.0})
feat['campaign_engagement'] = pd.concat(
    [media.mean(axis=1), discuss.clip(upper=6) / 6.0, primary_flag], axis=1
).mean(axis=1)

# 13. issue_position_certainty [WEAK PROXY] — non-DK rate across 3 issue-position items
jobs = clean_neg(to_num('V241252'), floor=1)
certainty_items = pd.DataFrame({
    'jobs': jobs.notna(),
    'aid_poor': aid_poor.notna(),
    'equal_opp': equal_opp.notna(),
})
feat['issue_position_certainty'] = certainty_items.mean(axis=1)

# =============================================================================
# OUTCOME VARIABLE — POST-election vote choice (full sample), falling back to
# PRE-election item (early voters interviewed before Election Day)
# =============================================================================
outcome = vote24

# =============================================================================
# FILTER + IMPUTE + SAVE
# =============================================================================
missing_pct = feat.isna().mean(axis=1)
valid_mask = (missing_pct < 0.5) & outcome.notna()
feat = feat[valid_mask].reset_index(drop=True)
outcome = outcome[valid_mask].reset_index(drop=True)

print(f"\nRespondents with valid outcome + <50% missing features: {len(feat)}")

missingness = feat.isna().mean().sort_values(ascending=False)
print("\nFeature missingness (before imputation):")
print(missingness)

for col in feat.columns:
    feat[col] = feat[col].fillna(feat[col].median())

# Demographics carried as metadata (NOT features) for the Appendix F prompt block
age = clean_neg(to_num('V241458x'), floor=18)[valid_mask].reset_index(drop=True)
gender = clean_neg(to_num('V241551'), floor=1).map(
    {1: 'Man', 2: 'Woman', 3: 'Nonbinary', 4: 'Other'})[valid_mask].reset_index(drop=True)
educ_label = clean_neg(to_num('V241463'), floor=1).map({
    **{k: 'Less than high school' for k in range(1, 9)},
    9: 'High school diploma', 10: 'Some college', 11: 'Associate degree',
    12: 'Associate degree', 13: "Bachelor's degree", 14: "Master's degree",
    15: 'Professional degree', 16: 'Doctorate'})[valid_mask].reset_index(drop=True)

feat['demo_age'] = age.values
feat['demo_gender'] = gender.values
feat['demo_education'] = educ_label.values
feat['vote_choice'] = outcome.values
feat.to_csv(os.path.join(OUT_DIR, 'psi_features.csv'), index=False)

print(f"\nBuilt {len(feat.columns) - 1} features (of 18 in paper's schema, 5/5 moral foundations")
print("are ANES-classic-battery PROXIES, not canonical MFQ; social_proof unavailable)")
print(f"\nOutcome distribution:\n{outcome.value_counts(dropna=False)}")

feature_status = {
    "cognitive_processing": {
        "analytical_thinking": "SOLID (education)",
        "information_seeking": "SOLID (count of 4 media sources mentioned; 'none' reverse item excluded)",
        "cognitive_flexibility": "SOLID (2016->2020 vote switch; PAST behavior only, no 2024 outcome)",
        "motivated_reasoning": "PROXY (predicted-winner/party-ID match x confidence; no 2024 outcome)",
    },
    "social_influence": {
        "political_identity_strength": "SOLID (classic 7pt party ID)",
        "social_proof": "UNAVAILABLE - no item, NOT built",
        "authority_deference": "SOLID (trust govt in Washington)",
        "emotional_reactivity": "SOLID (variance across 5 candidate feeling thermometers)",
        "loss_aversion": "PROXY (inverse household income bracket)",
        "peer_influence": "SOLID (days discussed politics w/ family/friends)",
    },
    "moral_foundations": {
        "care_foundation": "PROXY (ANES aid-to-poor spending item, NOT canonical MFQ)",
        "fairness_foundation": "PROXY (ANES equal-opportunity/egalitarianism item, NOT canonical MFQ)",
        "loyalty_foundation": "WEAK PROXY (ANES child-rearing 'good manners' item, NOT canonical MFQ)",
        "authority_foundation": "PROXY (ANES child-rearing 'obedience' item, NOT canonical MFQ)",
        "sanctity_foundation": "PROXY (ANES traditional-family-values item, NOT canonical MFQ)",
    },
    "domain_knowledge": {
        "political_knowledge": "PROXY (single item: correct US Senate term length)",
        "campaign_engagement": "SOLID composite (media count + discussion days + primary vote)",
        "issue_position_certainty": "WEAK PROXY (non-DK rate across 3 issue items)",
    },
}
with open(os.path.join(OUT_DIR, 'feature_status.json'), 'w') as f:
    json.dump(feature_status, f, indent=2)
print("\nSaved feature_status.json, psi_features.csv")
