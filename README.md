# Longitudinal Personality Prediction — Synthetic Demonstration

Does adding earlier history improve prediction beyond earlier personality and
current condition? This standalone portfolio demonstration compares five Ridge
feature sets using invented longitudinal measurements and outcomes.

**Every case, measurement, target, and numerical result in this demonstration is
fictional. This project does not reproduce the SPAN study's findings, validate
questionnaire scoring, or support causal or clinical conclusions.** No RIS
connection, lab-data transfer, or API call is used.

## Start here

Open this folder in VS Code and use Python 3.9 or newer. If you need a separate
environment, run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

`requirements-tested.txt` records the exact scientific-library versions used
for the local verification. Generate fictional inputs and run the benchmark:

```bash
python3 scripts/generate_synthetic_data.py
python3 scripts/run_demo.py
```

The local working copy and downloadable archive include example fictional
inputs and aggregate reports. Generation and evaluation refuse to overwrite
their existing files/directories. To make another run:

```bash
python3 scripts/generate_synthetic_data.py --output-dir data/another_demo --seed 7
python3 scripts/run_demo.py --input-dir data/another_demo --out-dir outputs/another_demo
```

There is no cluster path default, inherited-module import, or research-data
download step. A synthetic provenance marker documents the generator's intended
input type; the marker does not prove arbitrary externally supplied records
are fictional. Use only this project's generated inputs.

## Model comparisons

| Model | Predictors | Count |
| --- | --- | ---: |
| `M1_ALL_CURRENT` | Five earlier personality scores plus current BDI, physical health, mental health, social functioning | 9 |
| `BDI_HISTORY_CONTROL` | Current predictors plus four BDI history summaries | 13 |
| `PLUS_HSI_HISTORY` | BDI-history control plus eight HSI history summaries | 21 |
| `PLUS_SAS_HISTORY` | BDI-history control plus four SAS history summaries | 17 |
| `PLUS_HSI_SAS_HISTORY` | BDI-history control plus all HSI/SAS history summaries | 25 |

Each model predicts five future outcomes separately: Agreeableness,
Conscientiousness, Extraversion, Negative Emotionality, and Openness, coded
`A`, `C`, `E`, `N`, and `O`. This reproduces the selected ablation's model
hierarchy. It does not add a standalone M0 model or reproduce the report's
demographics, trajectories, alternative algorithms, or subgroup analyses.

The earlier script's `BDI_W06_MINUS_PRIOR_MEAN` column was not a predictor in
these five models, so this demo omits it. `NEO_*`, `BDI`, `HSI`, and `SAS` names
are retained to illustrate the reviewed schema. The fictional values are not
real questionnaire responses or validated clinical measurements. The target
column's `PROVISIONAL` prefix is inherited naming, not evidence about scoring
status in this synthetic demonstration.

## Time order and new feature construction

The generator creates 250 invented people by default, split into 200 training
and 50 reserved test cases. Each has six ordered predictor waves and a later
outcome at wave 11. Earlier personality is available at wave 6. Current
condition uses wave 6; BDI history uses waves 1–5, and HSI/SAS history uses
waves 2–5. Predictor construction rejects any supplied wave after the cutoff.

The four summaries are the observed mean, latest observed value, population
standard deviation (`ddof=0`), and observed count. No-history cases have three
missing summaries and count zero. The original raw-to-summary construction
was not audited; these are explicit new demo conventions, not a claim of
exact replication of the lab's aggregation/scoring code. Calendar timing is
not modeled, and no six-month interval is inferred.

Toy distributions, missingness, effect sizes, and noise are hand-chosen. Some
outcomes include illustrative history associations. These are not fitted to
participant data or copied from the progress report's empirical distributions.
Model rankings are whatever the fixed generator and evaluation produce; no
particular method is guaranteed to win. Missing observations can also change
the informational value of history even without a separate causal process.

## Evaluation and safeguards

One feature row is constructed per fictional training person. All five models
and all five outcomes use the same five shuffled outer folds. Inside each
outer training portion, four-fold inner cross-validation selects Ridge alpha
from 16 logarithmically spaced values between 0.001 and 10,000 using MAE.

Median imputation, missingness indicators, and scaling are inside the tuned
pipeline. Completely missing feature columns are retained. Preprocessing is
therefore fitted inside each training split. Every training person must
receive exactly one outer validation prediction, with disjoint fit/validation
indices. This is ordinary row-level KFold on one-row-per-person inputs, not
a general repeated-window/grouped-CV implementation.

The loader checks split overlap, cohort alignment, duplicate outcome IDs,
duplicate person/wave measurements, temporal cutoff, earlier personality,
current BDI, and finite later outcomes. Optional history/current measurements
may be missing. Shared CSVs are initially read as strings for cohort checks;
reserved rows are removed before numeric conversion, feature calculation,
fitting, or scoring. The reserved set receives no confirmatory evaluation.

Selection and comparisons are exploratory. Nested CV controls ordinary
training/tuning leakage but does not establish causal effects, scientific
validity, or independent confirmation after multiple research decisions.

## Generated files

| Location | Contents |
| --- | --- |
| `data/synthetic/measurements.csv` | Fictional case/wave predictor measurements |
| `data/synthetic/outcomes.csv` | Separate fictional wave-11 outcomes |
| `data/synthetic/split.json` | Fictional training and reserved-test IDs and seed |
| `data/synthetic/synthetic_manifest.json` | Generator provenance and file hashes |
| `outputs/demo/domain_ablation_nested_cv_SYNTHETIC.csv` | Five outcome-level comparisons and MAE differences |
| `outputs/demo/metrics_nested_cv_SYNTHETIC.csv` | MAE, RMSE, R², Pearson, Spearman for each outcome/model |
| `outputs/demo/fold_metrics_nested_cv_SYNTHETIC.csv` | Outer-fold errors and selected alpha values |
| `outputs/demo/run_details_SYNTHETIC.json` | Configuration, audit counts, versions, hashes, and limitations |

Negative differences favor the added-history model. No significance test,
uncertainty interval, or automatic winning-model declaration is produced by
this selected benchmark. Reports contain aggregate results, without case-level
predictions. Generated inputs and reports are excluded by `.gitignore`.

## Contributions and scope

Sean Qin reports that scripts within his longitudinal-study folder were
created during his work. This adaptation uses only source excerpts he supplied
in chat from the domain-ablation script and selected definitions in its
dependencies. It does not copy those dependencies wholesale. `src/features.py`,
the fictional generator, local loader, tests, and modular packaging are new
demo implementations. See `CONTRIBUTIONS.md`.

No lab datasets, real identifiers, protected research outputs, or historical
numerical findings are included. This is an adaptation of a selected workflow,
not an archive of the original project or an independently audited authorship
history. Published as a portfolio demonstration at Sean Qin's direction. No
project-wide open-source license has been added; third-party components retain
their applicable licenses and rights.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Tests use temporary fictional inputs and toy arrays. They check temporal
cutoffs, exact feature groups, missing history, reserved-case exclusion,
split/identity validation, reproducibility, preprocessing/tuning isolation,
shared model folds, aggregate metric consistency, and overwrite protection.

## Source map

| File | Responsibility |
| --- | --- |
| `src/settings.py` | Feature groups and benchmark settings |
| `src/synthetic.py` | Fictional measurement/outcome generation |
| `src/features.py` | Past-only summary construction |
| `src/data.py` | Synthetic training cohort validation |
| `src/evaluation.py` | Nested Ridge fitting and comparisons |
| `src/cli.py` | Local execution and aggregate reports |
| `scripts/` | Generation and benchmark entry points |
| `tests/test_pipeline.py` | Behavioral and isolation tests |
