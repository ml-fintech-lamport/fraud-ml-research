# Dataset and feature decisions

**Dataset:** `datasets/creditcard.csv` (ULB credit-card fraud dataset)  
**Status:** working v1 contract; confirm the demo data source with Backend and Data Science.

## Objective and data

Predict whether a transaction is fraudulent (`Class = 1`) or legitimate (`Class = 0`). The service returns the model prediction, fraud probability, uncertainty score and model version. The Spring risk service applies business policy (`APPROVE`, `BLOCK`, `REVIEW`).

The raw file contains 284,807 rows and 31 columns, with 492 fraud examples (about 0.173%). It has numeric fields `Time`, `V1`–`V28`, `Amount`, and `Class`. The `V1`–`V28` fields are anonymized transformed components; `Amount` is the transaction amount. The dataset is highly imbalanced, so PR-AUC / Average Precision, recall, precision and MCC matter more than accuracy alone.

## Model input

- **Target:** `Class`; training label only, never sent to the prediction endpoint.
- **Features for v1:** `V1`–`V28` and `Amount` (29 numeric values).
- **Excluded for v1:** `Time`, pending confirmation that its meaning and availability match inference.
- Preserve the raw CSV. The benchmark removes exact duplicate rows in memory and records counts in metadata; this policy should be reviewed against dataset provenance.

## Evaluation protocol

The reproducible benchmark is `src/benchmarking/benchmark_models.py`. It reserves a stratified 20% reference partition and evaluates Logistic Regression, Random Forest, XGBoost, Linear SVM and MLP on identical 5-fold × 3-repeat stratified folds in the remaining training partition. It writes one row per model/repeat/fold/metric to `reports/benchmarks/final/benchmark_metrics_long.csv`, along with summary and metadata files.

Preprocessing must be fitted within each training fold. Class weights are computed or applied inside the fold; any future resampling must occur only inside the training pipeline. Use validation data—not the test partition—to tune hyperparameters, calibration or operating thresholds. The reference partition has already been consulted for baseline diagnostics and is not an untouched final test set.

## JSON integration contract

The request includes `transaction_id` and a `features` object with exactly the 29 numeric fields. It must not include `Class`. The response includes `transaction_id`, `prediction`, `probability`, `uncertainty`, `model_version` and `inference_ms`. See `contracts/ml/` for versioned request/response schemas.

`prediction` is the model's binary label and does not replace the risk decision. Document the probability threshold and uncertainty method; a scalar uncertainty value is meaningful only alongside its formula and limitations.

## Integration constraint

The backend cannot derive anonymized `V1`–`V28` from ordinary fields such as amount, currency, country or merchant category. For the demo, agree on a simulator that selects a dataset row, generates a transaction ID and sends its 29 features; keep `Class` solely on the evaluation side. If the demo must use business-like fields, select a compatible dataset and define an available feature transformation before the API integration is finalized.

## Team decisions confirmed

- ULB is retained for the simulator; the backend will send the dataset's 29 features.
- `Time` is excluded from the v1 model input and JSON contract.
- Exact duplicate rows are removed from the modeling copy; the raw CSV stays unchanged.
- The input schema is the versioned schema under `contracts/ml/`.
- Uncertainty is the disagreement score from three calibrated models; the review threshold still needs agreement from Data Science and Risk Management.

## Décisions ML confirmées pour le contrat v1

- **Schéma d’entrée :** `transaction_id` et exactement 29 features numériques `V1`–`V28` + `Amount`; `Class` n’est jamais envoyé à l’API. Les schémas versionnés de `contracts/ml/` font autorité.
- **`Time` :** gardé dans le dataset source pour traçabilité, exclu des features d’entraînement et du JSON v1. Le split courant est stratifié aléatoire, pas temporel.
- **Doublons :** le CSV brut reste intact; les lignes strictement identiques sont retirées dans la copie de modélisation avant le split (1 081 lignes dans la version actuellement analysée).
- **Prétraitement :** StandardScaler dans les pipelines LR/SVM/MLP; aucune mise à l’échelle pour les modèles d’arbres. Les poids de classe sont calculés/utilisés à l’intérieur des plis d’entraînement; pas de SMOTE dans le pipeline v1.
- **Incertitude :** le candidat calibré est un ensemble de trois modèles issus de la CV sigmoid. `uncertainty = clip(2 × écart-type population des trois probabilités membres, 0, 1)`. C’est un score de désaccord, pas une probabilité d’erreur ni un intervalle de confiance.

## Holdout du simulateur et indépendance

`src/data/prepare_simulator_holdout.py` crée `datasets/splits/simulator_holdout.csv` à partir du split stratifié fixe déjà utilisé dans les diagnostics. `Class` reste dans ce CSV local pour l’évaluation hors ligne; l’exemple JSON généré ne contient que `transaction_id` et les 29 features.

**Limite :** ce holdout a déjà été consulté dans les analyses de baseline/calibration. Il convient au simulateur et à l’intégration, mais ne doit pas être présenté comme un test final indépendant. Pour une estimation finale indépendante, il faut une source de données nouvelle et non consultée (ou attendre un flux de transactions ultérieur) et la garder verrouillée jusqu’à la fin du choix et du réglage du modèle.
