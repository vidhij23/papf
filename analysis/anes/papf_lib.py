#!/usr/bin/env python3
"""
Shared PAPF library.

Implements, per the paper:
- Appendix B: 4-component CoT feature extractor (keyword match, VADER
  sentiment amplification, position decay, regex importance statements),
  coefficients (alpha,beta,gamma,delta)=(0.4,0.2,0.3,0.1), l1-normalized.
- Appendix C (Table 6): System 1/2 feature classification (political).
- Appendix E.1: DIS issue/demographic classification (political).
- Appendix G: DPS threshold rules, MFP activation (median+0.5*sigma), and
  the verbatim cognitive-steering instruction library.
- Appendix F: prompt template.

IMPLEMENTATION NOTES:
- The original keyword lexicons (built by 3 annotators, kappa=0.81) are lost;
  the lexicons below are a fresh reconstruction and were NOT re-validated by
  independent annotators.
- Features are the ANES Time Series reconstruction (17 of 18; proxies
  documented in feature_status.json).
"""
import contextlib
import re
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_VADER = SentimentIntensityAnalyzer()

ALPHA, BETA, GAMMA, DELTA = 0.4, 0.2, 0.3, 0.1

# =============================================================================
# Keyword lexicons (reconstructed; 8-15 terms per category)
# =============================================================================
LEXICONS = {
    "analytical_thinking": [
        "analyze", "analysis", "logical", "rational", "evidence", "reasoning",
        "educated", "education", "informed", "critical thinking", "weigh",
        "evaluate", "systematic", "deliberate",
    ],
    "information_seeking": [
        "news", "media", "read", "research", "follow politics", "informed",
        "sources", "newspaper", "coverage", "stay updated", "seek information",
        "fact-check", "look into",
    ],
    "cognitive_flexibility": [
        "open-minded", "change my mind", "switch", "reconsider", "flexible",
        "swing voter", "independent thinker", "crossed party lines",
        "willing to change", "open to", "persuadable", "undecided",
    ],
    "motivated_reasoning": [
        "confirm", "already believe", "want to believe", "my side",
        "biased", "wishful", "convinced", "dismiss", "ignore evidence",
        "partisan lens", "rationalize", "justify",
    ],
    "political_identity_strength": [
        "democrat", "republican", "party", "partisan", "liberal",
        "conservative", "identity", "loyal to the party", "party member",
        "political affiliation", "base", "ticket",
    ],
    "authority_deference": [
        "government", "institution", "trust the", "authority", "official",
        "leaders", "expert", "establishment", "respect for", "legitimate",
        "law and order", "obey",
    ],
    "emotional_reactivity": [
        "feel", "feeling", "angry", "anger", "fear", "afraid", "excited",
        "passionate", "emotional", "outraged", "love", "hate", "disgust",
        "enthusiasm", "anxious",
    ],
    "loss_aversion": [
        "risk", "lose", "loss", "afraid of losing", "protect", "threat",
        "worse off", "economic anxiety", "cost", "afford", "insecurity",
        "worried about", "harm", "danger",
    ],
    "peer_influence": [
        "friends", "family", "neighbors", "community", "people around",
        "everyone I know", "peers", "social circle", "discussed with",
        "talk about politics", "others think", "influence",
    ],
    "social_proof": [
        "endorsement", "endorsed", "celebrities", "everyone is", "popular",
        "bandwagon", "others support", "people like them", "peer pressure",
        "what others think", "social influence", "follow the crowd",
    ],
    "care_foundation": [
        "care", "compassion", "protect the vulnerable", "help", "suffering",
        "welfare", "kindness", "empathy", "hurt", "needy", "poor",
        "healthcare", "safety net",
    ],
    "fairness_foundation": [
        "fair", "fairness", "justice", "equal", "equality", "rights",
        "deserve", "cheat", "equity", "level playing field", "just",
        "proportional", "opportunity",
    ],
    "loyalty_foundation": [
        "loyal", "loyalty", "group", "team", "our country", "solidarity",
        "betray", "stand together", "patriot", "us versus them", "belong",
        "community values",
    ],
    "authority_foundation": [
        "tradition", "respect", "order", "obedience", "hierarchy", "elders",
        "discipline", "structure", "chain of command", "rule of law",
        "established", "institution",
    ],
    "sanctity_foundation": [
        "sacred", "sanctity", "purity", "faith", "religious", "god",
        "moral decay", "traditional values", "degrade", "wholesome", "sin",
        "church", "family values", "decency",
    ],
    "political_knowledge": [
        "policy", "legislation", "congress", "senate", "constitution",
        "facts", "record", "platform", "term", "branch of government",
        "electoral", "informed about",
    ],
    "campaign_engagement": [
        "campaign", "rally", "debate", "primary", "canvass", "volunteer",
        "donate", "yard sign", "engaged", "active in", "attention to the race",
        "follow the election",
    ],
    "issue_position_certainty": [
        "certain", "sure", "firm", "conviction", "strongly believe",
        "no doubt", "clear position", "definite", "settled", "confident",
        "decided", "unwavering",
    ],
}

# =============================================================================
# Appendix C (Table 6) — System 1/2 classification, political datasets.
# peer_influence stands in for the paper's social_proof (documented deviation).
# Domain-knowledge features are unclassified in Table 6 and excluded from DPB.
# =============================================================================
S1_FEATURES = [
    "political_identity_strength", "motivated_reasoning", "loss_aversion",
    "peer_influence", "social_proof", "authority_deference",
    "emotional_reactivity", "care_foundation", "loyalty_foundation",
    "authority_foundation", "sanctity_foundation",
]
S2_FEATURES = [
    "information_seeking", "analytical_thinking", "cognitive_flexibility",
    "fairness_foundation",
]

# =============================================================================
# Appendix E.1 — DIS issue/demographic classification, political datasets.
# =============================================================================
ISSUE_FEATURES = [
    "information_seeking", "analytical_thinking", "cognitive_flexibility",
    "loss_aversion", "care_foundation", "fairness_foundation",
]
DEMO_FEATURES = [
    "political_identity_strength", "motivated_reasoning", "peer_influence",
    "social_proof", "authority_deference", "emotional_reactivity",
    "loyalty_foundation", "authority_foundation", "sanctity_foundation",
]

EPS = 1e-8

# =============================================================================
# Appendix B — CoT feature extraction
# =============================================================================
_IMPORTANCE_RE_TEMPLATE = (
    r"({kw})[^.!?]*\b(is|are|was|were)\b[^.!?]*\b"
    r"(important|crucial|key|primary|the main|central|decisive)\b"
)


def _sentences(text):
    return re.split(r"(?<=[.!?])\s+", text)


def extract_llm_weights(cot_text, feature_names):
    """Return l1-normalized w_LLM over feature_names per Appendix B (Eq. 7)."""
    text = cot_text.lower()
    tokens = text.split()
    L = max(len(tokens), 1)
    sents = _sentences(text)

    weights = {}
    for feat in feature_names:
        lex = LEXICONS.get(feat, [])
        if not lex:
            weights[feat] = 0.0
            continue

        # KM: normalized keyword frequency
        count = 0
        first_pos = None
        for kw in lex:
            kw_l = kw.lower()
            for m in re.finditer(re.escape(kw_l), text):
                count += 1
                tok_pos = len(text[:m.start()].split())
                if first_pos is None or tok_pos < first_pos:
                    first_pos = tok_pos
        km = count / L

        # SA: mean |VADER compound| of sentences containing a keyword,
        # applied as multiplicative emphasis on KM
        sa = 0.0
        if count > 0:
            sent_scores = []
            for s in sents:
                if any(kw.lower() in s for kw in lex):
                    sent_scores.append(abs(_VADER.polarity_scores(s)["compound"]))
            if sent_scores:
                sa = km * float(np.mean(sent_scores))

        # PW: linear position decay on first mention
        pw = 0.0
        if first_pos is not None:
            pw = km * (1.0 - 0.5 * (first_pos / L))

        # IS: binary regex importance statement
        is_flag = 0.0
        kw_alt = "|".join(re.escape(k.lower()) for k in lex)
        if re.search(_IMPORTANCE_RE_TEMPLATE.format(kw=kw_alt), text):
            is_flag = 1.0

        weights[feat] = ALPHA * km + BETA * sa + GAMMA * pw + DELTA * is_flag

    total = sum(weights.values())
    if total > 0:
        weights = {k: v / total for k, v in weights.items()}
    return weights


# =============================================================================
# Metrics
# =============================================================================
def pas(w_h, w_llm, feature_names):
    hv = np.array([w_h.get(f, 0.0) for f in feature_names])
    lv = np.array([w_llm.get(f, 0.0) for f in feature_names])
    nh, nl = np.linalg.norm(hv), np.linalg.norm(lv)
    if nh == 0 or nl == 0:
        return 0.0
    return float(hv @ lv / (nh * nl))


def dpb(w_llm, available=None):
    """DPB over the S1/S2 features present in this dataset. Restricting to
    `available` prevents structurally-absent features (e.g. moral foundations
    on Battleground) from counting as zero-weight S1 mass and silently biasing
    the ratio toward System 2."""
    s1_set = [f for f in S1_FEATURES if available is None or f in available]
    s2_set = [f for f in S2_FEATURES if available is None or f in available]
    if not s1_set or not s2_set:
        return np.nan
    s1 = np.mean([w_llm.get(f, 0.0) for f in s1_set])
    s2 = np.mean([w_llm.get(f, 0.0) for f in s2_set])
    return float(s2 / (s1 + s2 + EPS))


def dis(w_llm, available=None):
    issue_set = [f for f in ISSUE_FEATURES if available is None or f in available]
    demo_set = [f for f in DEMO_FEATURES if available is None or f in available]
    if not issue_set or not demo_set:
        return np.nan
    issue = np.mean([w_llm.get(f, 0.0) for f in issue_set])
    demo = np.mean([w_llm.get(f, 0.0) for f in demo_set])
    return float(issue / (demo + issue + EPS))


# =============================================================================
# Appendix G — framework mapping and steering library
# =============================================================================
STEERING_LIBRARY = {
    "S1": [
        "Respond quickly with your immediate reactions and gut feelings",
        "Trust your first instincts and intuitions",
        "Let your emotional responses guide your judgment",
        "Focus on what feels right rather than lengthy analysis",
    ],
    "S2": [
        "Provide thoughtful, well-reasoned responses",
        "Show your analytical process step-by-step",
        "Consider multiple perspectives before deciding",
        "Use logical reasoning and evidence-based thinking",
        "Question assumptions and examine alternatives",
    ],
    "social_identity": [
        "Reference your political identity",
        "Express loyalty to your group and its values",
        "Frame issues in terms of what benefits your community",
        "Consider how your decision reflects on your group",
    ],
    "care": [
        "Consider the impact on vulnerable individuals",
        "Prioritize compassion and harm prevention",
        "Protect those who cannot protect themselves",
    ],
    "fairness": [
        "Apply principles of justice and equal treatment",
        "Value reciprocity and proportionality",
        "Ensure outcomes are equitable",
    ],
    "loyalty": [
        "Value group solidarity over individual preferences",
        "Prioritize collective interests",
        "Stand by your community",
    ],
    "authority": [
        "Respect established institutions and hierarchies",
        "Follow traditional leadership and expertise",
        "Value order and structure",
    ],
    "purity": [
        "Uphold moral standards and sacred values",
        "Avoid degradation and maintain integrity",
        "Preserve what is sacred",
    ],
    "motivated_reasoning": [
        "Interpret information to support your existing beliefs",
        "Be skeptical of sources that contradict your worldview",
        "Seek evidence that confirms your values",
    ],
    "liberty": [
        "Prioritize personal freedom and autonomy",
        "Question restrictions on individual choice",
        "Value self-determination",
    ],
}

MF_KEYS = {
    "care_foundation": "care",
    "fairness_foundation": "fairness",
    "loyalty_foundation": "loyalty",
    "authority_foundation": "authority",
    "sanctity_foundation": "purity",
}


def assign_dps(mu_norm):
    """Appendix G.1.1 political DPS thresholds, on [0,1]-normalized persona means."""
    s1 = (mu_norm.get("political_identity_strength", 0) > 0.7
          or mu_norm.get("emotional_reactivity", 0) > 0.6
          or mu_norm.get("motivated_reasoning", 0) > 0.65)
    s2 = (mu_norm.get("analytical_thinking", 0) > 0.7
          or mu_norm.get("information_seeking", 0) > 0.6
          or mu_norm.get("cognitive_flexibility", 0) > 0.65)
    if s1 and not s2:
        return "S1-dominant"
    if s2 and not s1:
        return "S2-dominant"
    if s1 and s2:
        return "Mixed"
    mid = [mu_norm.get(f, 0) for f in ("political_identity_strength", "analytical_thinking")]
    if all(0.4 <= v <= 0.6 for v in mid):
        return "Mixed"
    return "Balanced"


def activate_foundations(persona_means_by_id):
    """Appendix G.1.2: foundation f activates for persona k when
    mu_k^f > median_j(mu_j^f) + 0.5*std_j(mu_j^f)."""
    activations = {pid: [] for pid in persona_means_by_id}
    for feat, mf_key in MF_KEYS.items():
        vals = np.array([m.get(feat, np.nan) for m in persona_means_by_id.values()])
        if np.all(np.isnan(vals)):
            continue
        thresh = np.nanmedian(vals) + 0.5 * np.nanstd(vals)
        for pid, m in persona_means_by_id.items():
            if not np.isnan(m.get(feat, np.nan)) and m[feat] > thresh:
                activations[pid].append(mf_key)
    return activations


def build_steering_instructions(dps, foundations, motivated_high=False):
    """2-5 instructions per Appendix G: one DPS + activated foundations (+MR)."""
    instr = []
    dps_key = "S1" if dps == "S1-dominant" else ("S2" if dps == "S2-dominant" else None)
    if dps_key:
        instr.append(STEERING_LIBRARY[dps_key][0])
        instr.append(STEERING_LIBRARY[dps_key][1])
    else:
        instr.append(STEERING_LIBRARY["S2"][2])  # balanced: consider multiple perspectives
    for f in foundations[:3]:
        instr.append(STEERING_LIBRARY[f][0])
    if motivated_high and len(instr) < 5:
        instr.append(STEERING_LIBRARY["motivated_reasoning"][0])
    return instr[:5]


# =============================================================================
# Appendix F — prompt template
# =============================================================================
FEATURE_INTERPRETATION = {
    "analytical_thinking": "education-based analytical disposition",
    "information_seeking": "breadth of news/media consumption",
    "cognitive_flexibility": "history of crossing party lines",
    "motivated_reasoning": "tendency toward belief-consistent predictions",
    "political_identity_strength": "strength of party identification",
    "authority_deference": "trust in government institutions",
    "emotional_reactivity": "polarization of feelings toward candidates",
    "loss_aversion": "economic vulnerability and anxiety",
    "peer_influence": "frequency of political discussion with family/friends",
    "care_foundation": "support for protecting the vulnerable",
    "fairness_foundation": "commitment to equal opportunity",
    "loyalty_foundation": "value placed on conformity",
    "authority_foundation": "value placed on obedience",
    "sanctity_foundation": "emphasis on traditional family values",
    "political_knowledge": "factual political knowledge",
    "campaign_engagement": "active engagement with the campaign",
    "issue_position_certainty": "firmness of issue positions",
}

QUESTION_BLOCK = """Scenario: It is the 2024 U.S. presidential election. This person is deciding how to vote for President.

Question: Who did this person vote for in the 2024 presidential election?

Options:
  A) Kamala Harris (Democrat)
  B) Donald Trump (Republican)
  C) Someone else / another candidate

Think step-by-step and explain your reasoning about how this person would decide. Then provide your final answer as a single line: "FINAL ANSWER: A" or "FINAL ANSWER: B" or "FINAL ANSWER: C"."""


def demographics_block(row):
    age = row.get("demo_age")
    age_str = "80 or older" if age == 80 else (str(int(age)) if age == age else "unknown")
    return (f"DEMOGRAPHICS:\n"
            f"  Age:       {age_str}\n"
            f"  Gender:    {row.get('demo_gender', 'unknown')}\n"
            f"  Education: {row.get('demo_education', 'unknown')}")


def profile_block(row, feature_names, top_k=5, z_context=None):
    """Top-k distinguishing features with values and interpretations."""
    if z_context is not None:
        ranked = sorted(feature_names, key=lambda f: abs(z_context[f](row[f])), reverse=True)
    else:
        ranked = feature_names
    lines = []
    for f in ranked[:top_k]:
        lines.append(f"  - {f}: {row[f]:.2f} ({FEATURE_INTERPRETATION.get(f, f)})")
    return "PSYCHOLOGICAL PROFILE (Top {} Distinguishing Features):\n{}".format(
        top_k, "\n".join(lines))


def full_profile_block(row, feature_names):
    lines = [f"  - {f}: {row[f]:.2f} ({FEATURE_INTERPRETATION.get(f, f)})" for f in feature_names]
    return "PSYCHOLOGICAL PROFILE (all features, 0-1 scales unless noted):\n" + "\n".join(lines)


def build_prompt_vanilla(row):
    system = "You are predicting how a specific American voter voted, based on their profile."
    user = f"{demographics_block(row)}\n\n{QUESTION_BLOCK}"
    return system, user


def build_prompt_papf(row, feature_names, persona_type, dps, foundations, instructions, z_context=None):
    steer = "\n".join(f"  {i}" for i in instructions)
    system = f"""You are simulating a person with a specific psychological profile.

=== PERSONA TYPE: {persona_type} ===

COGNITIVE FRAMEWORK:
  Dual-Process Style: {dps}
  Moral Foundations: {', '.join(foundations) if foundations else 'none distinguishing'}

COGNITIVE STEERING INSTRUCTIONS:
{steer}

{profile_block(row, feature_names, z_context=z_context)}

{demographics_block(row)}

IMPORTANT: Respond as this persona would, maintaining consistency with these psychological characteristics."""
    return system, QUESTION_BLOCK


def build_prompt_generic_steering(row):
    """E6Zs/AC baseline: same style of psychological/moral steering language,
    NO persona assignment, NO respondent-specific psychological profile."""
    system = """You are simulating an American voter deciding how to vote.

COGNITIVE STEERING INSTRUCTIONS:
  Consider both your immediate gut feelings and deliberate analysis
  Consider moral values such as care, fairness, loyalty, authority, and sanctity
  Consider the impact on vulnerable individuals
  Respect established institutions and hierarchies where that matters to you

IMPORTANT: Reason the way a real person would, drawing on intuition, moral values, and identity, not just abstract analysis."""
    user = f"{demographics_block(row)}\n\n{QUESTION_BLOCK}"
    return system, user


def build_prompt_continuous(row, feature_names):
    """AC/E6Zs baseline: full continuous psychological profile, NO clustering,
    NO steering instructions."""
    system = f"""You are simulating a person with a specific psychological profile.

{full_profile_block(row, feature_names)}

{demographics_block(row)}

IMPORTANT: Respond as this person would, consistent with the psychological profile above."""
    return system, QUESTION_BLOCK


def parse_final_answer(text):
    m = re.search(r"FINAL ANSWER:\s*([ABC])", text, re.IGNORECASE)
    if m:
        return {"A": "Harris", "B": "Trump", "C": "Other"}[m.group(1).upper()]
    return None


def parse_final_letter(text):
    m = re.search(r"FINAL ANSWER:\s*([ABC])", text, re.IGNORECASE)
    return m.group(1).upper() if m else None


# =============================================================================
# WVS profile — swaps the political constants for the WVS 28-feature schema
# (paper Table 8 for S1/S2; Appendix E.3 for issue/demographic). DISBELIEF is
# unclassified in Table 8 and excluded from DPB. Call apply_wvs_profile()
# before extracting/scoring WVS responses.
# =============================================================================
WVS_LEXICONS = {
    "AUTONOMY": ["autonomy", "independent", "self-determination", "own choices",
                 "individual freedom", "decide for myself", "self-directed",
                 "personal agency", "free will"],
    "I_NONOBED": ["obedience", "disobey", "question orders", "blind obedience",
                  "refuse to comply", "independence from authority", "defy",
                  "not obey", "challenge instructions"],
    "DEFIANCE": ["defiance", "challenge norms", "rebel", "resist", "nonconform",
                 "break convention", "push back", "dissent", "protest against"],
    "SCEPTICISM": ["skeptical", "skepticism", "question claims", "doubt",
                   "critical thinking", "verify", "evidence", "scrutinize",
                   "not take at face value"],
    "I_NATIONALISM": ["nation", "national pride", "patriot", "country first",
                      "homeland", "national identity", "proud of my country",
                      "sovereignty", "flag"],
    "I_AUTHORITY": ["authority", "respect for authority", "obedience", "leaders",
                    "hierarchy", "deference", "strong leader", "order",
                    "chain of command"],
    "I_TRUSTARMY": ["army", "military", "armed forces", "soldiers", "defense",
                    "trust the military", "national defense", "troops"],
    "I_TRUSTPOLICE": ["police", "law enforcement", "officers", "trust the police",
                      "public safety", "policing", "cops"],
    "I_TRUSTCOURTS": ["courts", "judiciary", "judges", "legal system",
                      "justice system", "rule of law", "trust the courts",
                      "judicial"],
    "VOICE": ["political participation", "civic", "engage politically", "vote",
              "have a say", "voice", "public affairs", "political engagement"],
    "I_VOICE1": ["petition", "conventional participation", "contact officials",
                 "community meeting", "civic participation", "organize",
                 "campaign", "political activity"],
    "I_VOICE2": ["protest", "demonstration", "boycott", "strike", "march",
                 "activism", "street protest", "direct action"],
    "RELATIVISM": ["relativism", "depends on circumstances", "no absolute",
                   "context-dependent", "different for everyone", "subjective",
                   "case by case", "not black and white"],
    "I_ABORTLIB": ["abortion", "reproductive", "pregnancy", "pro-choice",
                   "terminate", "women's right to choose", "reproductive freedom"],
    "I_HOMOLIB": ["homosexuality", "gay", "lesbian", "same-sex", "lgbt",
                  "sexual orientation", "queer", "same sex couples"],
    "I_DIVORLIB": ["divorce", "separation", "end a marriage", "marital breakdown",
                   "leave a marriage", "remarry"],
    "EQUALITY": ["equality", "equal rights", "gender equality", "equal treatment",
                 "discrimination", "egalitarian", "equal opportunity", "parity"],
    "CHOICE": ["personal choice", "freedom to choose", "individual choice",
               "liberty", "free to decide", "life choices", "self-expression"],
    "I_NORM1": ["tradition", "traditional", "customs", "the old ways", "heritage",
                "ancestors", "time-honored", "conventional values"],
    "I_NORM2": ["conformity", "fit in", "social expectations", "what others expect",
                "social norms", "proper behavior", "respectable", "appropriate"],
    "I_NORM3": ["civic duty", "obligation", "responsibility to society", "taxes",
                "obey the law", "duty", "citizenship", "rule-following"],
    "SACSECVAL": ["secular", "sacred", "religious authority", "secular values",
                  "separation of church", "rational", "worldly", "spiritual authority"],
    "RESEMAVAL": ["self-expression", "survival", "quality of life", "material security",
                  "post-material", "well-being", "emancipative", "flourishing"],
    "I_DEVOUT": ["devout", "devotion", "pious", "faithful", "god-fearing",
                 "deeply religious", "spiritual commitment"],
    "I_RELIGIMP": ["religion important", "faith matters", "religious values",
                   "guided by faith", "religion in my life", "importance of god"],
    "I_RELIGBEL": ["believe in god", "religious belief", "afterlife", "heaven",
                   "hell", "soul", "divine", "creed"],
    "I_RELIGPRAC": ["pray", "prayer", "worship", "attend services", "church",
                    "mosque", "temple", "religious practice", "rituals"],
    "DISBELIEF": ["atheist", "agnostic", "not religious", "secular person",
                  "no faith", "irreligious", "unbeliever", "skeptic of religion"],
}

WVS_S1 = ["I_NATIONALISM", "I_AUTHORITY", "I_TRUSTARMY", "I_TRUSTPOLICE",
          "I_TRUSTCOURTS", "I_VOICE2", "I_NORM1", "I_NORM2", "I_DEVOUT",
          "I_RELIGIMP", "I_RELIGBEL", "I_RELIGPRAC"]
WVS_S2 = ["AUTONOMY", "I_NONOBED", "DEFIANCE", "SCEPTICISM", "VOICE", "I_VOICE1",
          "RELATIVISM", "I_ABORTLIB", "I_HOMOLIB", "I_DIVORLIB", "EQUALITY",
          "CHOICE", "I_NORM3", "SACSECVAL", "RESEMAVAL"]
WVS_ISSUE = ["AUTONOMY", "SCEPTICISM", "DEFIANCE", "I_NONOBED", "VOICE", "I_VOICE1",
             "RELATIVISM", "I_ABORTLIB", "I_HOMOLIB", "I_DIVORLIB", "EQUALITY",
             "CHOICE", "SACSECVAL", "RESEMAVAL", "I_NORM3"]
WVS_DEMO = ["I_NATIONALISM", "I_AUTHORITY", "I_TRUSTARMY", "I_TRUSTPOLICE",
            "I_TRUSTCOURTS", "I_NORM1", "I_NORM2", "I_DEVOUT", "I_RELIGIMP",
            "I_RELIGBEL", "I_RELIGPRAC", "I_VOICE2", "DISBELIEF"]

WVS_INTERPRETATION = {
    "AUTONOMY": "personal autonomy orientation", "I_NONOBED": "rejection of blind obedience",
    "DEFIANCE": "willingness to challenge norms", "SCEPTICISM": "critical-thinking disposition",
    "I_NATIONALISM": "national identity strength", "I_AUTHORITY": "deference to authority",
    "I_TRUSTARMY": "trust in the military", "I_TRUSTPOLICE": "trust in the police",
    "I_TRUSTCOURTS": "trust in the courts", "VOICE": "political engagement",
    "I_VOICE1": "conventional political participation", "I_VOICE2": "protest participation",
    "RELATIVISM": "moral relativism", "I_ABORTLIB": "abortion tolerance",
    "I_HOMOLIB": "tolerance of homosexuality", "I_DIVORLIB": "divorce tolerance",
    "EQUALITY": "gender-equality support", "CHOICE": "value of personal choice",
    "I_NORM1": "traditional norm adherence", "I_NORM2": "conformity norm adherence",
    "I_NORM3": "civic-duty norm adherence", "SACSECVAL": "secular vs sacred values",
    "RESEMAVAL": "self-expression vs survival values", "I_DEVOUT": "religious devotion",
    "I_RELIGIMP": "importance of religion", "I_RELIGBEL": "religious belief strength",
    "I_RELIGPRAC": "religious practice frequency", "DISBELIEF": "secular/atheist orientation",
}


# --- schema switching -------------------------------------------------------
# The political and WVS schemas use different lexicons and different S1/S2,
# issue and demographic feature lists. These live as module-level constants, so
# switching schemas mutates module state.
#
# apply_wvs_profile() must be reversible: a script
# that touched WVS and then a political dataset in the same interpreter silently
# scored the political responses with the WVS lexicons - producing wrong numbers
# with no error raised. The political
# constants are now snapshotted at import and the switch is reversible, queryable
# and available as a context manager.
_POLITICAL_SCHEMA = {
    'LEXICONS': LEXICONS,
    'S1_FEATURES': S1_FEATURES,
    'S2_FEATURES': S2_FEATURES,
    'ISSUE_FEATURES': ISSUE_FEATURES,
    'DEMO_FEATURES': DEMO_FEATURES,
    'FEATURE_INTERPRETATION': FEATURE_INTERPRETATION,
}
_ACTIVE_SCHEMA = 'political'


def _set_schema(name, mapping):
    global LEXICONS, S1_FEATURES, S2_FEATURES, ISSUE_FEATURES
    global DEMO_FEATURES, FEATURE_INTERPRETATION, _ACTIVE_SCHEMA
    LEXICONS = mapping['LEXICONS']
    S1_FEATURES = mapping['S1_FEATURES']
    S2_FEATURES = mapping['S2_FEATURES']
    ISSUE_FEATURES = mapping['ISSUE_FEATURES']
    DEMO_FEATURES = mapping['DEMO_FEATURES']
    FEATURE_INTERPRETATION = mapping['FEATURE_INTERPRETATION']
    _ACTIVE_SCHEMA = name


def active_schema():
    """Return 'political' or 'wvs' - which lexicon set is currently loaded."""
    return _ACTIVE_SCHEMA


def apply_wvs_profile():
    """Swap module-level constants to the WVS schema. Reversible: call
    apply_political_profile() to switch back, or prefer the use_schema()
    context manager."""
    _set_schema('wvs', {
        'LEXICONS': WVS_LEXICONS,
        'S1_FEATURES': WVS_S1,
        'S2_FEATURES': WVS_S2,
        'ISSUE_FEATURES': WVS_ISSUE,
        'DEMO_FEATURES': WVS_DEMO,
        'FEATURE_INTERPRETATION': WVS_INTERPRETATION,
    })


def apply_political_profile():
    """Restore the political (ANES / Battleground) schema."""
    _set_schema('political', _POLITICAL_SCHEMA)


@contextlib.contextmanager
def use_schema(name):
    """Scoped schema switch, guaranteed to restore on exit.

        with P.use_schema('wvs'):
            w = P.extract_llm_weights(text, wvs_features)
        # political lexicons are active again here

    This is the safe way to process more than one dataset in a single process.
    """
    if name not in ('political', 'wvs'):
        raise ValueError(f"unknown schema {name!r}; expected 'political' or 'wvs'")
    previous = active_schema()
    apply_wvs_profile() if name == 'wvs' else apply_political_profile()
    try:
        yield
    finally:
        apply_wvs_profile() if previous == 'wvs' else apply_political_profile()
