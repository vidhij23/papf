# PAPF — Process-Aligned Persona Framework

Conditioning LLMs to simulate individual survey respondents, and measuring what
the simulation actually relies on.

A respondent is encoded as a vector of psychological features (ψ), grouped into
personas by unsupervised clustering, mapped onto cognitive-theory frameworks,
and rendered as steering instructions. Metrics are computed from the model's
chain-of-thought (alignment with the human feature-importance profile, System
1/2 balance, issue vs. demographic focus), from its predictions (association
structure, distributional calibration, counterfactual reliance), and from its
internal representations (linear decodability of the true outcome).

## Layout

    analysis/
      anes/papf_lib.py           core library: CoT extractor, metrics,
                                 framework mapping, prompt builders
      anes/                      ANES 2024 Time Series pipeline + results
      battleground/              battleground survey pipeline + results
      wvs/                       World Values Survey Wave 7 pipeline + results
      cross_model_summary.py     cross-model comparison
      frontier_analysis.py       fidelity vs. bits of individuating information
      calibration_analysis.py    distributional calibration + sample adequacy
      pas_null_correction.py     chance-level correction for cosine metrics
      association_structure.py   behavioural analogue of the alignment metric
      PIPELINE_AND_CHANGES.md    pipeline, code map, review response
      RESEARCH_DIRECTION.md      thesis, results to date, planned work

    package_paper_pipeline.sh    build a reproduction-only package
    package_for_advisor.sh       build the full package

Each dataset directory follows the same six stages:

    build_features.py       raw survey    -> ψ features
    rf_baseline.py          ψ + outcome   -> human importance vector w_H
    persona_discovery.py    ψ             -> personas (UMAP + HDBSCAN)
    prep_experiment.py      personas      -> steering text + all prompts
    run_experiment.py       prompts       -> model responses (resumable)
    analyze_experiment.py   responses     -> metrics

## Install

    python -m venv .venv && source .venv/bin/activate
    pip install numpy pandas scikit-learn scipy umap-learn hdbscan \
                vaderSentiment openai python-dotenv torch transformers

Create a `.env` (gitignored, never committed):

    OPENAI_API_KEY=...
    FIREWORKS_API_KEY=...     # optional, for the open-model grid

## Data

No data is kept in this repository. It ships separately as `papf_datasets.zip`
(14 MB, 74 files):

    raw/           battleground survey workbook (not publicly available)
    processed/     psi features, personas, human importance vectors w_H
    results/       prompts sent, model responses, computed metrics
    MANIFEST.txt   every file with size and SHA-256 prefix
    README.md      data dictionary and column descriptions

With that unpacked, every analysis script runs with no API access and no source
survey files, because all derived data is included.

### Source surveys

ANES and WVS are **not** redistributed — both require individual registration
and a data-use agreement. Download the exact releases below, then point the
build scripts at your copies via environment variables:

| Dataset | Release | Source | Variable |
|---|---|---|---|
| ANES 2024 Time Series | `anes_timeseries_2024_csv_20250808.csv` (24 MB) | electionstudies.org | `ANES_TIMESERIES_CSV` |
| WVS Wave 7 | `WVS_Cross-National_Wave_7_csv_v6_0.csv` (182 MB) | worldvaluessurvey.org | `WVS_WAVE7_CSV` |
| Battleground Wave 2 | in `papf_datasets.zip` under `raw/` | — | `BATTLEGROUND_XLSX` |

```
export ANES_TIMESERIES_CSV=/path/to/anes_timeseries_2024_csv_20250808.csv
export WVS_WAVE7_CSV=/path/to/WVS_Cross-National_Wave_7_csv_v6_0.csv
export BATTLEGROUND_XLSX=/path/to/battleground_wave2.xlsx
```

Each defaults to a sensible location if unset; no paths are hardcoded.

### Scale

| Dataset | Respondents | Features built | Personas |
|---|---|---|---|
| ANES 2024 Time Series | 3,887 usable | 17 of 18 | 8 |
| Battleground Wave 2 | 1,000 | 12 of 18 | 8 |
| WVS Wave 7 | 89,687 after leakage exclusions | 25 | 14 |

13,083 cached model calls across all arms and five model families. Every
LLM-evaluated condition uses N = 252 respondents, stratified by persona ×
outcome, seeded, and identical across conditions so comparisons are paired.

## Usage

    python anes/build_features.py
    python anes/rf_baseline.py
    python anes/persona_discovery.py
    python anes/prep_experiment.py
    python anes/run_experiment.py
    python anes/analyze_experiment.py

`run_experiment.py` is resumable and keyed on (respondent, condition), so it can
be interrupted and restarted. `--provider fireworks --model <id> --tag <name>`
runs the same prompts against another provider; `--pilot N` tries a small batch.

Analysis scripts read only cached JSON/CSV/JSONL, so reported numbers can be
regenerated with no API access:

    python cross_model_summary.py
    python frontier_analysis.py
    python calibration_analysis.py
    python association_structure.py
    python pas_null_correction.py

## Conditions

`vanilla`, `generic_steering`, `continuous_profile`, `papf`, `wrong_persona`,
plus six information-capacity arms (`party_only`, `persona_label`, `top1`,
`top3`, `top5`, `continuous_norm`).

## Note on lexicon schemas

`papf_lib` carries two schemas — political and WVS — differing in lexicons and in
the System 1/2, issue and demographic feature lists. Use the scoped switch when
processing more than one dataset in a single process:

    with papf_lib.use_schema('wvs'):
        w = papf_lib.extract_llm_weights(text, wvs_features)

`active_schema()` reports which is loaded; `apply_political_profile()` restores
the default. Switching used to be irreversible per process, which silently
scored political responses with WVS lexicons.

## Documentation

`analysis/PIPELINE_AND_CHANGES.md` — what each stage does, where it lives, what
changed relative to the original design, and the review response.

`analysis/RESEARCH_DIRECTION.md` — the measurement thesis, results to date, and
what remains to run.
