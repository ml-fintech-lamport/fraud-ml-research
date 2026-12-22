# FinTech Fraud ML

*Repository `fraud-ml-research` — fraud MLOps platform, role p2.*

Machine-learning component for the FinTech fraud-risk platform. It compares the five required classifiers on the ULB credit-card dataset, tracks repeat/fold-level results for statistical analysis, and provides a FastAPI inference candidate for integration with the Spring risk-management service.

## Current status

- Dataset, target and proposed API features: `docs/dataset-and-feature-decisions.md`.
- Required benchmark: Logistic Regression, Random Forest, XGBoost, Linear SVM and MLP. All candidates use the same repeated stratified folds.
- Benchmark artifacts: `reports/benchmarks/final/`.
- Preliminary tuning and calibration artifacts: `reports/benchmarks/final/` and `reports/calibration/`. They are diagnostic.
- Generalisation evidence (does the model predict or memorise?): `reports/validation/`.
- Class-imbalance strategy comparison: `reports/benchmarks/imbalance_strategies/`.
- Inference latency: `reports/evaluation/inference_latency.json`.
- Uncertainty with a coverage guarantee (Mondrian conformal prediction): `reports/uncertainty/`.
- PCA / t-SNE / UMAP projections and the measurement explaining the model's errors: `reports/visualization/`.
- **Champion candidate: calibrated XGBoost**, selected by the documented tie-break rule in
  `reports/model_selection/champion_decision.md`. Random Forest is retained as challenger.
  No production alias and no business threshold are assigned; the independent final
  evaluation in `reports/evaluation/final_independent_evaluation_protocol.md` still applies.
- Scope conformity and open defects: `reports/audit/conformity_and_gaps.md`.
- Statistical testing and MLflow tracking/registry are coordinated with the data scientist; shared MLflow hosting is coordinated with DevOps.

## Layout

```text
datasets/                 local dataset (not committed)
docs/                     data and feature decisions; API notes
contracts/ml/             versioned JSON request/response schemas
examples/                 example request for backend integration
models/                   local calibrated artifacts (not committed)
notebooks/                data exploration
reports/benchmarks/final/ repeat/fold benchmark, tuning and validation
reports/benchmarks/imbalance_strategies/  resampling vs class weighting
reports/benchmarks/equal_budget_tuning/   finalists tuned at an identical budget
reports/validation/       generalisation, grouped and temporal protocols
reports/uncertainty/      conformal prediction: coverage guarantees and routing
reports/visualization/    PCA/t-SNE/UMAP projections and dashboard coordinates
reports/audit/            scope conformity and open defects
reports/calibration/      calibration and uncertainty diagnostics
reports/handoffs/         MLflow and data-science handoff
reports/archive/          retained working materials, outside the final workflow
src/benchmarking/         reproducible benchmark/tuning scripts
src/validation/           generalisation / memorisation protocols
src/evaluation/           inference-latency measurement
src/uncertainty/          Mondrian conformal prediction
src/visualization/        dimensionality-reduction projections
src/data/                 deterministic simulator holdout preparation
src/statistics/           dependence-corrected benchmark analysis and MLflow logging
src/calibration/          calibration and uncertainty scripts
src/service/              FastAPI inference service
src/training/             baseline training script
```

## Setup

Use Python 3.14, create the local environment and install pinned dependencies:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Do not commit `.venv` or local model artifacts.

## Obtain the dataset

The raw file is **excluded from Git** on purpose (size, and it is not ours to redistribute).
Every reproduction step below needs it present at `datasets/creditcard.csv`.

| | |
|---|---|
| **Dataset** | Credit Card Fraud Detection |
| **Provider** | Machine Learning Group, Université Libre de Bruxelles (ULB) |
| **Source** | <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud> |
| **Licence** | Database Contents License (DbCL) v1.0 — <https://opendatacommons.org/licenses/dbcl/1-0/> |
| **Content** | Anonymised card transactions by European cardholders, September 2013. `V1`–`V28` are PCA components the provider does not disclose; `Time`, `Amount` and `Class` are raw. |

### Download

With the [Kaggle CLI](https://github.com/Kaggle/kaggle-api) (needs a Kaggle account and an
API token at `~/.kaggle/kaggle.json`):

```powershell
pip install kaggle
kaggle datasets download -d mlg-ulb/creditcardfraud -p datasets --unzip
```

Or download the archive manually from the page above and extract `creditcard.csv` into
`datasets/`.

### Verify what you got

The scripts assume this exact shape; check it before running a 15-minute benchmark on the
wrong file:

```powershell
python -c "import pandas as pd; d = pd.read_csv('datasets/creditcard.csv'); print(d.shape, int(d.Class.sum()), list(d.columns[:3]), list(d.columns[-2:]))"
```

Expected: **284807 rows × 31 columns**, **492 fraud rows** (0.173 %), columns starting
`Time, V1, V2` and ending `Amount, Class`.

### Licence and citation

The DbCL v1.0 governs the *contents* of the database and incorporates the Open Database
License (ODbL) v1.0 by reference, whose terms its section 2.2 requires you to comply with.
In practice, for this project: **keep the file out of Git, do not redistribute it, and cite
the source.**

The provider asks that work using the data cite:

> A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi. *Calibrating Probability with
> Undersampling for Unbalanced Classification.* IEEE Symposium Series on Computational
> Intelligence (SSCI), Cape Town, 2015, pp. 159–166. DOI
> [10.1109/SSCI.2015.33](https://doi.org/10.1109/SSCI.2015.33)

> **Note.** The licence field above is the one published on the dataset's Kaggle data card.
> Kaggle serves that page only to a browser, so it could not be re-read automatically when
> this section was written — confirm it on the page before redistributing anything derived
> from the data.

### What we do not use

`Time` is dropped before training. It counts seconds from the first transaction of a single
48-hour capture, so it encodes a row's position in that capture rather than anything that
transfers to live traffic. The model consumes `V1`–`V28` and `Amount` only — see
`contracts/ml/feature_schema.json`.

## Reproduce the five-model benchmark

From the repository root:

```powershell
python src/benchmarking/benchmark_models.py
```

The script removes exact duplicate rows in memory, uses `Class` as target and `V1`–`V28` plus `Amount` as features, reserves the fixed stratified 20% reference partition, and evaluates all five models on the same 5-fold × 3-repeat stratified CV splits in the remaining training partition. XGBoost class weighting is calculated inside each training fold. The script writes per-fold/per-metric rows, a mean/std/median summary and protocol metadata to `reports/benchmarks/final/`.

The reference partition has previously been inspected for a diagnostic baseline, so it is not an untouched final test set. Do not describe those diagnostics as an independent final evaluation. Threshold 0.5 (or zero decision margin for Linear SVM) is descriptive only; the business decision and human-review policy belong to the risk service and must be selected using validation data.

## Prepare the dataset-row simulator sample

Run `python src/data/prepare_simulator_holdout.py` to create a local labeled simulator CSV under `datasets/splits/` and regenerate `examples/predict_request.v1.json`. The CSV retains `Class` for offline evaluation; the JSON request omits it. This is the previously inspected diagnostic holdout, suitable for integration but not an independent final evaluation set.

Other scripts in `src/benchmarking/` perform preliminary tuning/validation. Run the benchmark first; compare tuned candidates under a common protocol before selecting a champion. Do not infer statistical significance from fold averages alone.

## Generalisation checks, imbalance strategies and latency

Fraud is 0.17% of this dataset, so repeated CV alone cannot show whether a model
generalises or merely recognises frauds it has already seen. Run the four-protocol
check:

```powershell
python src/validation/generalization_protocol.py
```

It compares random CV against group-aware CV (near-duplicate fraud bursts kept inside
one fold), a temporal split (train on the past, score the future) and a permuted-label
negative control, and writes `reports/validation/`. Findings and their limits are in
`reports/validation/generalization_and_memorization.md`.

Compare class-imbalance strategies - none, class weighting, under-sampling, SMOTE and
the SMOTEENN/SMOTETomek hybrids:

```powershell
python src/benchmarking/compare_imbalance_strategies.py --with-leaky-demo
python src/benchmarking/compare_imbalance_strategies.py --skip-hybrids   # much faster
```

Every resampler runs inside the training fold only; validation folds keep the real
prevalence, and the metadata asserts that with a leakage self-check. `--with-leaky-demo`
additionally resamples before the split on purpose, to quantify how much that common
mistake inflates the score. The hybrids dominate the runtime (about four minutes per
fold); `--skip-hybrids` drops them.

Tune both finalists under one identical budget, then revalidate them on the shared
repeated protocol:

```powershell
python src/benchmarking/tune_finalists_equal_budget.py
```

This supersedes the earlier unequal searches (XGBoost over 6 configurations, Random
Forest over 4 in `reports/archive/`).

Measure per-request inference latency, which task 2 of the brief requires:

```powershell
python src/evaluation/measure_inference_latency.py
```

It reports single-row latency with and without the uncertainty computation, under both
the artefact's pickled `n_jobs` and `n_jobs=1`. The difference is large for Random
Forest: on a one-row request a tree ensemble with `n_jobs=4` spends most of its time
dispatching threads. The service therefore sets threads explicitly rather than
inheriting the pickled value.

## Uncertainty with a coverage guarantee

The ensemble-disagreement score does order a review queue, but not meaningfully: the
median relative gap between consecutive distinct values is 5.5e-07. (An earlier claim
that 93.2% of rows were tied came from an undocumented 8-decimal rounding; at full
precision the champion has 3.2% ties. Random Forest, however, really is 98.2% tied, and
fills 82% of a 10%-capacity queue arbitrarily.) Mondrian - class-conditional - conformal
prediction replaces the score with a checkable promise:

```powershell
python src/uncertainty/conformal_prediction.py
```

Class conditioning is the point. A marginal guarantee is worthless at 0.17% prevalence:
a predictor that misses *every* fraud still delivers 99.83% marginal coverage. Each
class gets its own alpha, because they do different jobs - the fraud alpha is the
business promise, the legitimate alpha sets the review volume.

Delivered coverage matches the promise to the fourth decimal on the legitimate class.
The decisive finding is operational: to guarantee 95% fraud coverage XGBoost routes
17.8% of traffic to review, Random Forest 99.8%. See
`reports/uncertainty/conformal_prediction_findings.md`.

Routing the review queue by the conformal rule instead of the disagreement score:

```powershell
python src/uncertainty/generate_champion_oof.py      # champion out-of-fold predictions (~4 min)
python src/uncertainty/conformal_review_routing.py
```

At the same review capacity and the same fraud capture, conformal routing costs about
**50x fewer automatic false alerts** than the threshold rule.

## Projections: PCA, t-SNE and UMAP

```powershell
python src/visualization/project_feature_space.py              # reuses cached coordinates
python src/visualization/project_feature_space.py --recompute  # redoes t-SNE and UMAP (~7 min)
```

Points are coloured by **out-of-fold** outcome, so the figures show generalisation
rather than training memory. `projection_coordinates.csv.gz` is the file the React
dashboard consumes - one row per transaction, with all three projections and the
outcome label, so the frontend computes nothing.

The projections turn out to explain the errors. Measured against the full 283,726-row
dataset, caught frauds sit in neighbourhoods that are 83.9% fraudulent; missed frauds in
neighbourhoods that are 5.6% fraudulent, and 68% of them have no fraud at all among their
20 nearest neighbours. The model classifies by neighbourhood and errs exactly where a
point's neighbourhood contradicts its label - which means the isolated frauds are a limit
of the feature representation, not of tuning. Details and caveats, including the fact
that V1-V28 are *already* principal components, are in
`reports/visualization/dimensionality_reduction_findings.md`.

## Tests

```powershell
python -m pytest tests -q
```

Two suites, 26 tests.

`tests/test_service_contract.py` (9) locks the behaviour the Spring risk service depends
on - above all that a contract violation returns 422 and never 5xx, because a 5xx would
make Spring retry a request that can never succeed.

`tests/test_ml_methods.py` (17) targets the claims the reports rest on rather than
incidental implementation: that the Mondrian conformal guarantee actually holds on
exchangeable data, that the routing accounting cannot lose or double-count a fraud, that
Holm adjustment is monotone and never optimistic, that each resampling strategy changes
the training fold the way its name promises, and that a figure's window never clips the
rows the figure is about.

Both suites were mutation-checked: breaking the conformal quantile's finite-sample `+1`,
or letting an auto-decision override a review, makes them fail.

## Data-science analysis and MLflow

Run the dependence-corrected pairwise analysis:

```powershell
python src/statistics/analyze_benchmark.py
```

It writes the statistical report and pairwise CSV under `reports/statistics/`. To log the five benchmark candidates, their fold histories, metadata and analysis artifacts to MLflow, run:

```powershell
python src/statistics/log_benchmark_to_mlflow.py
```

The logging script uses local SQLite by default (`mlflow.db`) or the `MLFLOW_TRACKING_URI` environment variable when configured. It records candidates and evidence but does not register or promote a champion. Do not register a production champion until the team agrees on acceptance criteria and has suitable independent evaluation data.

For the recall / false-alert / review-capacity sensitivity study on calibrated RF and XGBoost candidates, run:

```powershell
python src/statistics/analyze_threshold_tradeoffs.py
python src/statistics/log_threshold_sensitivity_mlflow.py
```

The first command performs calibrated 5-fold × 3-repeat sensitivity analysis and took about 15 minutes in the current environment. It writes out-of-fold scores and a threshold grid to `reports/threshold_analysis/`. The second adds two exploratory runs to the local MLflow experiment. Neither command selects or promotes a production threshold or model.

To register the champion and challenger in the local Model Registry, run:

```powershell
python src/statistics/register_champion_candidate.py
```

This registers the **equal-budget calibrated artefacts** behind the aliases
`champion-candidate` (XGBoost) and `challenger` (Random Forest), with input signatures. It
assigns no production alias or stage.

> A superseded script, `register_candidate_models.py`, registered the November artefacts
> instead and was **removed** — registering those against a shared server would publish a
> model that was never selected. Recover it from Git history if you need to inspect how the
> November versions were produced.

The local SQLite registry is for this project environment; DevOps must configure the shared tracking/registry service for team use.

#### Deleting MLflow runs: opt-in, scoped, and never someone else's

Two scripts can delete runs — `register_champion_candidate.py` and
`log_validation_and_champion_to_mlflow.py`. Both run against the team's shared MLflow
server, where other people log into the same experiment and a run of theirs can carry the
same name, so deletion is constrained by five rules:

1. **Nothing is deleted by default.** Pruning requires `--prune-duplicates`. Without it,
   superseded runs are simply kept.
2. **`--dry-run` lists what would be deleted** — run id, run name and start time — and
   deletes nothing.
3. **Scope is the script's own runs, for the current user.** Every run these scripts write
   carries `registered_by` (the MLflow account, or the OS user locally) and
   `registered_by_script`. A run missing either tag is never touched, whoever owns it —
   which includes every run logged before this safeguard existed.
4. **A non-local tracking URI requires confirmation.** Deleting against anything other
   than the local `mlflow.db` prompts for a typed `DELETE`, and refuses outright when
   there is no terminal unless `--yes` is passed.
5. **Only individual runs are ever deleted.** Never an experiment, never a registered
   model, never a model version.

```powershell
python src/statistics/register_champion_candidate.py --prune-duplicates --dry-run
```

### Requested rank-test supplement and threshold policy trade-offs

The repeated-CV benchmark also reports Friedman omnibus tests and paired Wilcoxon post-hoc comparisons with Holm correction. Run `python src/statistics/analyze_friedman_wilcoxon.py`, then log the report and CSV artifacts with `python src/statistics/log_friedman_wilcoxon_to_mlflow.py`. The rank-test p-values are marked nominal because folds from repeated CV overlap on this single dataset; the Nadeau–Bengio corrected paired t-test remains alongside them and is not overwritten.

Build the threshold/review trade-off report from the existing repeated-CV calibrated predictions with `python src/statistics/build_threshold_tradeoff_table.py`, then log it using `python src/statistics/log_threshold_tradeoffs_to_mlflow.py`. Outputs are under `reports/threshold_analysis/`. The 90%, 95% and 99% capture targets are illustrative scenario markers only. No production threshold, review capacity or champion is selected.

### Candidate decision and final evaluation preparation

The current evidence and provisional RF/XGBoost shortlist are in `reports/model_selection/candidate_selection_decision_brief.md`; the independent final-test protocol is in `reports/evaluation/final_independent_evaluation_protocol.md`. These reports do not select a production model or threshold. Log the evidence in local MLflow with `python src/statistics/log_candidate_selection_to_mlflow.py`.

## Inference service

The FastAPI service exposes `/predict`, `/health`, `/ready` and `/metrics`. See `docs/inference-service.md` and `contracts/ml/` for payload details. Start a local candidate with:

```powershell
$env:ML_MODEL_PATH = "models/fraud_xgboost_equal_budget_sigmoid_calibrated.joblib"
$env:ML_MODEL_VERSION = "xgboost-equal-budget-sigmoid-v2"
$env:ML_PREDICTION_THRESHOLD = "0.5"
$env:ML_INFERENCE_THREADS = "1"
uvicorn src.service.app:app --host 127.0.0.1 --port 8000
```

`ML_INFERENCE_THREADS` defaults to 1 and should stay there while one request scores one
transaction; raise it only if the service is changed to score batches. The default model
is the calibrated XGBoost champion candidate from
`reports/model_selection/champion_decision.md`.

This artifact is a candidate for integration, not a statistically promoted production model. The service returns the model prediction/probability/uncertainty/version; the Spring risk service applies `APPROVE`, `BLOCK` or `REVIEW` policy.

## Data and model limits

- `Class` is the label and must never be sent to `/predict`.
- `V1`–`V28` are anonymized components and cannot be recreated from ordinary transaction fields. For the demo, agree on a dataset-row simulator or select a compatible feature source.
- `Time` is excluded from v1 and should be reconsidered if a temporal split or production feature definition is adopted.
- PR-AUC / Average Precision is the main ranking measure for this highly imbalanced dataset. Accuracy alone is misleading.
- The uncertainty analysis uses model disagreement as a proxy; it is not a probability of error. Its ordering is near-degenerate (median relative gap 5.5e-07 for the champion; 98.2% literal ties for Random Forest), so conformal prediction replaces it - see `reports/uncertainty/`.
- The scenarios in `reports/threshold_analysis/` were computed with the November configurations, not the equal-budget champion. The conformal routing analysis regenerates champion out-of-fold predictions; the older threshold scenarios have not been regenerated.
- The champion is chosen by a documented tie-break rule, not by statistical superiority: Random Forest and XGBoost remain indistinguishable on PR-AUC. The defensible claim is that XGBoost is at least equal on the primary metric and better on every secondary criterion.
- Resampling is not used in v1. That decision is now measured rather than assumed; see `reports/benchmarks/imbalance_strategies/`.
- The holdout-based calibration analyses are diagnostic, not independent final evidence.
- Backend integration contract and the dataset-feature-source decision are documented in `reports/handoffs/backend_inference_contract.md`.
- DevOps shared MLflow setup handoff: `reports/handoffs/devops_mlflow_shared_tracking_handoff.md`.
- MLOps model deployment/integration handoff: `reports/handoffs/mlops_model_deployment_handoff.md`.
