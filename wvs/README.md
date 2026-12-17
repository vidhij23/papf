# Legacy prototype — does not implement the paper

`wvs_icpaf.py` and `wvs_icpaf_v2.py` are an earlier project ("ICPAF") that
predates the framework described in `analysis/`. They are kept here as project
history only and should not be used or cited as an implementation of it.

Verified differences from the described methodology:

- Model is `gpt-4o-mini` at temperature 0.3 with `max_tokens=100`, not a
  frontier model at temperature 0.7.
- **There is no chain-of-thought feature extractor at all.** Model output is a
  single letter plus a one-line explanation, so the alignment metric cannot be
  computed from it.
- `v1` computes the human importance baseline as a between/within-persona
  variance ratio rather than outcome-based feature importance; `v2` uses a
  random forest but averages over ten WVS outcomes at depth 8.
- DPB and DIS are derived from choice agreement against hardcoded trait rules
  and reference feature keys (`authority_respect`, `religiosity`) that do not
  exist in the data, so both silently default to 0.5.
- Persona discovery uses a fixed `min_cluster_size=200` with no silhouette sweep.

The working implementation is `analysis/anes/papf_lib.py` and the per-dataset
pipelines alongside it. See `analysis/PIPELINE_AND_CHANGES.md`.
