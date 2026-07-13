# Counting facilities, obscuring relations

Data and code for the article:

**Counting facilities, obscuring relations: Companion-animal care and uneven neighbourhood positions in Beijing**

## Scope

The repository reproduces the article's reported street-level analyses and survey models. It contains the analytical derivatives needed to rerun the neighbourhood-position summaries, conditional-intensity models, service-field comparisons, pet-service subclass models, built-form and commercial-context checks, neighbour-definition diagnostics, spatial permutation test, and survey models.

The release contains no manuscript, figure, or formatted table files. Figure-relevant quantities are reproduced from the analytical variables and checked with the same numerical assertions used for the manuscript results.

## Quick start

Python 3.9 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/run_all.py
```

The pipeline verifies every released input against `MANIFEST.csv`, recreates results under `outputs/`, and stops if any locked coefficient, standard error, p-value, sample size, role count, sensitivity result, permutation result, or survey estimate differs from the article's analytical record.

Successful execution ends with:

```text
Validated 23 result files and all locked manuscript claims.
Reproduction completed successfully.
```

## Repository contents

- `data/analytic/street_analysis.csv`: 339-street analytical frame, including WKT geometry, service counts, contextual covariates and pet-service subclasses.
- `data/analytic/street_roles.csv`: street-level local-hosting, surrounding-provision, distance and neighbourhood-position measures.
- `data/analytic/benchmark_service_counts.csv`: street aggregates for pet services and six comparison service fields.
- `data/analytic/built_form_controls.csv`: street-level road, intersection, compactness and building controls.
- `data/analytic/osm_landuse_controls.csv`: derived OpenStreetMap commercial and retail land-use measures.
- `data/analytic/commercial_poi_controls.csv`: aggregated non-pet and commercial POI controls.
- `data/analytic/survey_hospital.csv`: privacy-minimised hospital-choice analysis matrix.
- `data/analytic/survey_governance.csv`: privacy-minimised governance analysis matrix.
- `data/validation/`: aggregate POI validation metrics and confusion counts.
- `data/reference_results/`: frozen numerical results used by the strict consistency gate.
- `code/`: executable analysis, permutation, survey and validation modules.

## Reported-result checks

The final validation gate confirms, among other quantities:

- 339 street units and 2,740 observed pet-service establishments;
- 98 of 339 streets (28.9%) changing or requiring qualification when surrounding provision is considered;
- an alternative-topology range of 89-102 streets;
- conditional-intensity estimates based on 224 streets;
- 1,000 spatial permutations with seed `20260711` and joint empirical p = 0.004;
- hospital-choice model N = 189 and governance model N = 314.

## Data boundary

Raw Gaode/Amap POI records, commercial housing transactions, raw questionnaire exports, respondent IP addresses, timestamps, source fields, open-text answers and original respondent identifiers are not distributed. The repository instead provides the minimum street-level aggregates and recoded survey matrices needed to reproduce the reported analyses. This preserves provider restrictions and participant privacy while allowing all published analytical models to run locally.

The distance-band specification has a near-singular design matrix and is not numerically stable across linear-algebra libraries. Its locked diagnostic rows are therefore preserved in `data/reference_results/spatial_weight_sensitivity.csv`; KNN-6, KNN-8, KNN-10 and Queen models are recomputed on every run. The article uses the distance-band result only as a boundary test and does not interpret its unstable coefficient magnitudes.

## Licences

Code is released under the MIT License. Data licensing and source-specific terms are described in `LICENSE-DATA.md`.

## Citation

Please cite the associated article after publication.
