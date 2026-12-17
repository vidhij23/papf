#!/usr/bin/env python3
"""
Reconstruct psychological feature vector psi(x_i) for the Battleground dataset
(African-American oversample, N=1000) from raw survey items, per Appendix D.2
of "Mind the Gap" (18-feature political-dataset schema).

IMPORTANT — coverage caveat:
This survey instrument does NOT contain a Moral Foundations Questionnaire
battery, so all 5 moral-foundation features (care/fairness/loyalty/authority/
sanctity) are structurally unavailable and are NOT fabricated here. Several
other paper-specified features (loss_aversion, authority_deference,
peer_influence, issue_position_certainty) also have no direct item and are
reconstructed as coarse, clearly-labeled proxies rather than the original
operationalization. See FEATURE_STATUS below and mapping_report.md for the
full accounting.
"""
import pandas as pd
import numpy as np
import json
import os

IN_PATH = os.environ.get(
    "BATTLEGROUND_XLSX",
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "battleground",
        "HIPO_Battleground African American Survey_Wave 2_Raw data_2024.10.11.xlsx"))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT_DIR, exist_ok=True)

DK_STRINGS = {"(Don't know/refused)", "(Don't know/refuse", "(Refused)"}


def clean_dk(series):
    return series.where(~series.isin(DK_STRINGS), np.nan)


def ordinal_map(series, mapping):
    s = clean_dk(series)
    return s.map(mapping)


df = pd.read_excel(IN_PATH)
print(f"Loaded {len(df)} respondents, {len(df.columns)} columns")

feat = pd.DataFrame(index=df.index)

# =============================================================================
# COGNITIVE PROCESSING (4 features)
# =============================================================================

# 1. analytical_thinking [SOLID] — education-based proxy (years/20), per paper's own operationalization
EDUC_YEARS = {
    "No high school diploma": 10,
    "High school diploma": 12,
    "Some college": 14,
    "Trade school certificate": 13,
    "Associate degree": 14,
    "Bachelor's degree": 16,
    "Some post-graduate education": 17,
    "Master's degree (e.g. MA, MS, MSW, MDiv)": 18,
    "Doctorate or professional degree (e.g. PhD, MD, JD, DO)": 20,
}
educ_years = ordinal_map(df['EDUC'], EDUC_YEARS)
feat['analytical_thinking'] = educ_years / 20.0

# 2. information_seeking [SOLID] — mean news-consumption frequency across 8 sources
NEWS_FREQ = {
    "None of your news": 0.0,
    "A little of your news": 1/3,
    "Some of your news": 2/3,
    "A lot of your news": 1.0,
}
news_cols = [f"NEWSBAT_{c}" for c in "ABCDEFGH"]
news_scored = pd.DataFrame({c: ordinal_map(df[c], NEWS_FREQ) for c in news_cols})
feat['information_seeking'] = news_scored.mean(axis=1)

# 3. cognitive_flexibility [PROXY, past behavior/identity only — no 2024
# outcome used]. This instrument has no 2016-vote item, so we use
# cross-pressure: mismatch between current party identification and the 2020
# vote. Using PRESVOTE (the 2024 outcome we later predict) here would leak
# the RF target into a feature.
def party_of(vote):
    if pd.isna(vote):
        return np.nan
    v = str(vote)
    if 'Democrat' in v or 'Kamala Harris' in v or 'Joe Biden' in v:
        return 'D'
    if 'Republican' in v or 'Donald Trump' in v:
        return 'R'
    if 'Did not vote' in v or 'Refused' in v or "Don't know" in v:
        return np.nan
    return 'O'  # another candidate / undecided

PTYID_DIRECTION = {
    "Strong Democrat": 'D', "Weak Democrat": 'D', "Independent-lean Democrat": 'D',
    "Strong Republican": 'R', "Weak Republican": 'R', "Independent-lean Republican": 'R',
    "Independent": 'I',
}
pid_direction = clean_dk(df['PTYID1']).map(PTYID_DIRECTION)
party_2020 = df['PRESVOTE2020'].apply(party_of)

def flexibility_score(pid, p20):
    if pd.isna(pid) or pd.isna(p20):
        return np.nan
    if pid == 'I':
        return 0.5  # unanchored identity: moderate flexibility
    if pid == p20:
        return 0.0  # identity-consistent past vote
    return 1.0      # crossed party lines in 2020 relative to current identity

feat['cognitive_flexibility'] = [flexibility_score(a, b) for a, b in zip(pid_direction, party_2020)]

# 4. motivated_reasoning [PROXY] — bias in perceived OPPONENT's chance of winning
# Each respondent is only asked about the candidate they did NOT vote for.
# Perceiving the opponent as having "no chance" = strong directional/wishful bias.
# CAVEAT: which question a respondent received is outcome-dependent (survey
# branching), but the combined 1-chance value does not identify the candidate
# asked about, so it does not directly encode the vote. Distribution-level
# asymmetries remain possible; treat as a soft proxy.
CHANCE_MAP = {
    "No chance at all": 0.0,
    "A slight chance": 1/3,
    "Some chance": 2/3,
    "A good chance": 1.0,
}
trump_chance = ordinal_map(df['TRUMPCHANCE'], CHANCE_MAP)
harris_chance = ordinal_map(df['HARRISCHANCE'], CHANCE_MAP)
opponent_chance = trump_chance.combine_first(harris_chance)
feat['motivated_reasoning'] = 1.0 - opponent_chance

# =============================================================================
# SOCIAL INFLUENCE (built: 5 of 6 — peer_influence has no usable item, excluded)
# =============================================================================

# 5. political_identity_strength [SOLID] — PTYID1 7-point scale collapsed to strength
PTYID_STRENGTH = {
    "Strong Democrat": 1.0, "Strong Republican": 1.0,
    "Weak Democrat": 2/3, "Weak Republican": 2/3,
    "Independent-lean Democrat": 1/3, "Independent-lean Republican": 1/3,
    "Independent": 0.0,
}
feat['political_identity_strength'] = ordinal_map(df['PTYID1'], PTYID_STRENGTH)

# 6. social_proof [SOLID proxy] — magnitude of opinion movement from endorsements
ENDORSE_MAG = {
    "Makes no difference": 0.0,
    "Somewhat more motivated to vote for her": 0.5, "Somewhat less motivated to vote for her": 0.5,
    "Much more motivated to vote for her": 1.0, "Much less motivated to vote for her": 1.0,
}
endorse_cols = [f"ENDORSEBAT_{c}" for c in "ABCDE"]
endorse_scored = pd.DataFrame({c: ordinal_map(df[c], ENDORSE_MAG) for c in endorse_cols})
feat['social_proof'] = endorse_scored.mean(axis=1)

# 7. authority_deference [WEAK PROXY] — movement specifically from the
# "national security officials" (institutional/authority) endorsement only
feat['authority_deference'] = ordinal_map(df['ENDORSEBAT_A'], ENDORSE_MAG)

# 8. emotional_reactivity [SOLID] — variance across three candidate favorability ratings
FAV_MAP = {
    "Very unfavorable": 1, "Somewhat unfavorable": 2,
    "No opinion": 3, "Never heard of": 3,
    "Somewhat favorable": 4, "Very favorable": 5,
}
fav_cols = ['BIDENFAV', 'HARRISFAV', 'TRUMPFAV']
fav_scored = pd.DataFrame({c: ordinal_map(df[c], FAV_MAP) for c in fav_cols})
feat['emotional_reactivity'] = fav_scored.var(axis=1)

# 9. loss_aversion [WEAK PROXY] — economy/inflation named as top issue (binary)
ECON_LABELS = {"Economy/Jobs/Wages", "Inflation/Cost of living", "Taxes/Spending"}
issue_cols = ['ISSUEOE_1', 'ISSUEOE_2', 'ISSUEOE_3']
econ_flag = pd.Series(False, index=df.index)
for c in issue_cols:
    econ_flag = econ_flag | df[c].isin(ECON_LABELS)
feat['loss_aversion'] = econ_flag.astype(float)

# 10. peer_influence — UNAVAILABLE, no political-homogeneity item exists. NOT built.

# =============================================================================
# MORAL FOUNDATIONS (0 of 5) — UNAVAILABLE, no MFQ battery in this instrument.
# care_foundation, fairness_foundation, loyalty_foundation,
# authority_foundation, sanctity_foundation are NOT built. See feature_status.json.
# =============================================================================

# =============================================================================
# DOMAIN KNOWLEDGE (3 features)
# =============================================================================

# 11. political_knowledge [PROXY, single item] — correctly ID debunked claim as false
KNOWLEDGE_MAP = {
    "Definitely false": 1.0, "Probably false": 2/3,
    "Probably true": 1/3, "Definitely true": 0.0,
}
feat['political_knowledge'] = ordinal_map(df['PETS1'], KNOWLEDGE_MAP)

# 12. campaign_engagement [SOLID composite] — debate engagement + news hours + ballot
# completeness + excitement, z-scored components averaged
DEBATE_ENGAGE = {
    "Did not see or hear anything about the debate": 0.0,
    "Took in news coverage about the debate after it happened": 1/3,
    "Watched clips of the debate after it happened": 2/3,
    "Watched the whole debate": 1.0,
}
debate_engage = ordinal_map(df['DEBATE1_1'], DEBATE_ENGAGE)

NEWSHOURS_MAP = {
    "0 hours": 0.0, "Between 0 and 1 hour": 1/6, "Between 1 and 2 hours": 2/6,
    "Between 2 and 5 hours": 3.5/6, "Between 5 and 10 hours": 5/6, "Over 10 hours": 1.0,
}
newshours = ordinal_map(df['NEWSHOURS'], NEWSHOURS_MAP)

OFFICES_MAP = {
    "Only vote for President": 0.25, "Some of the offices and questions on the ballot": 0.5,
    "Most of the offices and questions on the ballot": 0.75,
    "All of the offices and questions on the ballot": 1.0,
}
offices = ordinal_map(df['OFFICES'], OFFICES_MAP)

EXCITE_MAP = {
    "Not too excited": 0.0, "A little excited": 1/3, "Somewhat excited": 2/3, "Very excited": 1.0,
}
excite1 = ordinal_map(df['EXCITED1'], EXCITE_MAP)
excite2 = ordinal_map(df['EXCITED2'], EXCITE_MAP)
excite = pd.concat([excite1, excite2], axis=1).mean(axis=1)

feat['campaign_engagement'] = pd.concat(
    [debate_engage, newshours, offices, excite], axis=1
).mean(axis=1)

# 13. issue_position_certainty [WEAK PROXY] — inverse DK/refused rate across issue items
certainty_items = pd.DataFrame({
    'issueoe': df['ISSUEOE_1'].notna() & (df['ISSUEOE_1'] != "(Don't know/refused)"),
    'issuebat_a': ~df['ISSUEBAT_A'].isin(DK_STRINGS | {"(Trust neither)", "(Trust both)"}),
    'issuebat_b': ~df['ISSUEBAT_B'].isin(DK_STRINGS | {"(Trust neither)", "(Trust both)"}),
    'issuebat_c': ~df['ISSUEBAT_C'].isin(DK_STRINGS | {"(Trust neither)", "(Trust both)"}),
})
feat['issue_position_certainty'] = certainty_items.mean(axis=1)

# =============================================================================
# OUTCOME VARIABLE — vote choice (y_i), collapsed to 3-way for RF target
# =============================================================================
def outcome_of(vote):
    if pd.isna(vote):
        return np.nan
    v = str(vote)
    if 'Democrat' in v and 'Lean' not in v:
        return 'Harris'
    if 'Republican' in v and 'Lean' not in v:
        return 'Trump'
    if 'Lean Democrat' in v:
        return 'Harris'
    if 'Lean Republican' in v:
        return 'Trump'
    return 'Other/Undecided'

outcome = df['PRESVOTE'].apply(outcome_of)

# =============================================================================
# IMPUTATION (median) + SAVE
# =============================================================================
missingness = feat.isna().mean().sort_values(ascending=False)
for col in feat.columns:
    feat[col] = feat[col].fillna(feat[col].median())

feat.insert(0, 'INTERNAL_ID', df['INTERNAL_ID'])
# Demographics carried as metadata (NOT features) for the prompt template
feat['demo_age'] = df['AGE_Numeric'].values
feat['demo_gender'] = df['GENDER'].values
feat['demo_education'] = clean_dk(df['EDUC']).values
feat['demo_state'] = df['REGION'].values
feat['vote_choice'] = outcome.values

feat.to_csv(os.path.join(OUT_DIR, 'psi_features.csv'), index=False)

print("\nFeature missingness (before imputation):")
print(missingness)
print(f"\nBuilt {len(feat.columns) - 2} features (of 18 in paper's schema); saved to psi_features.csv")
print(f"\nOutcome distribution:\n{outcome.value_counts(dropna=False)}")

feature_status = {
    "cognitive_processing": {
        "analytical_thinking": "SOLID",
        "information_seeking": "SOLID",
        "cognitive_flexibility": "PROXY (party-ID vs 2020-vote cross-pressure; past only, no 2024 outcome)",
        "motivated_reasoning": "PROXY (opponent win-chance perception bias)",
    },
    "social_influence": {
        "political_identity_strength": "SOLID",
        "social_proof": "SOLID proxy (endorsement-driven movement magnitude)",
        "authority_deference": "WEAK PROXY (single endorsement item only)",
        "emotional_reactivity": "SOLID",
        "loss_aversion": "WEAK PROXY (binary: economy/inflation named as top issue)",
        "peer_influence": "UNAVAILABLE - no item, NOT built",
    },
    "moral_foundations": {
        "care_foundation": "UNAVAILABLE - no MFQ battery in instrument, NOT built",
        "fairness_foundation": "UNAVAILABLE - no MFQ battery in instrument, NOT built",
        "loyalty_foundation": "UNAVAILABLE - no MFQ battery in instrument, NOT built",
        "authority_foundation": "UNAVAILABLE - no MFQ battery in instrument, NOT built",
        "sanctity_foundation": "UNAVAILABLE - no MFQ battery in instrument, NOT built",
    },
    "domain_knowledge": {
        "political_knowledge": "PROXY (single misinformation-identification item)",
        "campaign_engagement": "SOLID composite (debate engagement + news hours + ballot completeness + excitement)",
        "issue_position_certainty": "WEAK PROXY (inverse DK-rate across issue items)",
    },
}
with open(os.path.join(OUT_DIR, 'feature_status.json'), 'w') as f:
    json.dump(feature_status, f, indent=2)
print("\nSaved feature_status.json")
