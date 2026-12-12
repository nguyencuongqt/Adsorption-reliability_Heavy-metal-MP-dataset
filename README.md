# Null controls for machine-learning models of heavy-metal adsorption onto microplastics

Data, code and machine-readable results for the article

> Bui, V.K.H., Truong, H.B., Kravchenko, E., Bui, P.P.T., Liu, C., Tran, Q.B., Nguyen, X.C. *Stable but spurious: null controls expose study fingerprints in machine-learning models of heavy-metal adsorption onto microplastics.* Submitted to Environmental Modelling & Software.

The study audits machine-learning models trained on 1009 equilibrium observations of Cd(II), Cr(VI) and Hg(II) adsorption onto microplastics compiled from 23 published studies (148 experiments). It compares random, experiment-grouped and study-grouped cross-validation, tests 18 model–explainer pairs against typed null controls, compares row-permuted (Boruta) with study-structured shadow features, and checks every diagnostic on a ground-truth simulation with known drivers.

## Contents

| Path | Content |
|---|---|
| `data/modeling_dataset_v3.csv` | Analysis data set (1009 rows, 23 studies, 148 experiments) |
| `data/modeling_dataset_v3_changelog.csv`, `data/modeling_dataset_v2_changelog.csv` | Row-level corrections from v1 to v2 and from v2 to v3, re-checked against the source articles |
| `data/modeling_dataset.csv`, `data/modeling_dataset_v2.csv` | Earlier versions, kept so that the corrections can be reproduced (`scripts/make_corrected_dataset.py`, `scripts/make_dataset_v3.py`) |
| `data/study_registry.csv` | Study identifiers (AUT01–AUT23) and source articles |
| `configs.json` | Dataset path, validation design, fixed model parameters, null-feature seed |
| `src/adsorption_reliability/` | Feature construction, splits, models and null controls |
| `scripts/` | One script per analysis block; `reproduce_all.py` runs them all |
| `results/` | Machine-readable outputs behind every table and figure (see below) |
| `tests/` | Data, feature, split and configuration contracts |

| Results folder | Article | Script |
|---|---|---|
| `results/phase1_v3/` | Table 2–3, Fig. 2–3 (base analysis: EN, MLP, LightGBM; 20 partitions; 20 null seeds) | `run_phase1_reanalysis.py` |
| `results/phase2_v3/` | Fig. 4, Table S3, S4, S7 (missingness and 11 missing-data strategies) | `run_phase2_missing.py` |
| `results/phase3_v3/` | Table 2–3, Fig. 2–3 (extended analysis: RF, CatBoost, GPBoost, proxies, Boruta; study bootstrap) | `run_phase3_models.py`, `uncertainty_v3.py` |
| `results/phase3_group_shadow_real_v3_s20/` | Table 4 (shadow tests on the real data, 20 seeds) | `run_phase3_group_shadow_real.py` |
| `results/phase3_simulation/`, `results/phase3_simulation_nstudies/` | Fig. 5, Table S12–S13 (ground-truth simulation, 23 and 60/120 studies) | `run_phase3_simulation.py` |
| `results/phase3_shadow_validation/`, `results/phase3_shadow_validation_nstudies/` | Table S14 (validation of shadow types and decision rules) | `run_phase3_shadow_validation.py` |
| `results/nested_tuning_v3/` | Table S5 (fixed vs nested-tuned hyperparameters) | `run_nested_tuning_v3.py` |

Each results folder contains a `manifest` file with the library versions, seeds, data set and runtime of the run. Figures and manuscript files are not included.

## Installation

Python 3.12. With pip:

```
python -m pip install -r requirements.txt
```

or with conda: `conda env create -f environment.yml` and `conda activate adsorption-reliability-ems`.

## Reproduce

```
python -m pytest                      # data and pipeline contracts (seconds)
python scripts/reproduce_all.py       # all analyses (about 8–10 h on an 8-core laptop)
python scripts/reproduce_all.py --only simulation shadow_validation
```

Steps: `phase1`, `phase2`, `phase3`, `shadows_real`, `simulation`, `shadow_validation`, `nested_tuning`. All seeds are fixed; tree models run multi-threaded, so the last digits of some results can differ between machines.

The SHA-256 of `data/modeling_dataset_v3.csv` is `f005ccf8a103eca789777c51e378bbe300f886a6fa588cbbd342b1fdd2aef885`.

## Notes on the data

The compilation is a convenience sample of the literature, not the result of a systematic review. Values were extracted from tables, figures and supplementary material of the 23 source articles; covariates (pH, specific surface area, temperature, agitation speed) were recorded only when the article stated them for the isotherm experiments and are otherwise missing. Missingness is therefore a study attribute (see the article, Section 3.1).

## Interpretation boundary

Feature importance measures predictive relevance within a given model, feature representation and validation regime. It is not causal evidence.

## Licence and citation

Code: MIT licence (`LICENSE`). Data and results: Creative Commons Attribution 4.0 International (`LICENSE-DATA`). Please cite the article and the archived release (see `CITATION.cff`).

Contact: Xuan Cuong Nguyen, Duy Tan University, Da Nang, Vietnam (nguyenxuancuong4@duytan.edu.vn).
