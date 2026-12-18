# Sensitivity analysis: recall, false alerts and review load

> ## ⚠️ Rapport périmé — ne pas utiliser pour une décision
>
> **Ces scénarios décrivent un modèle qui n'est pas le champion.**
>
> Ils ont été calculés avec les configurations de **novembre**
> (XGBoost `n_estimators=250, max_depth=3` ; Random Forest `n_estimators=80,
> max_depth=16`), codées en dur dans `src/statistics/analyze_threshold_tradeoffs.py`.
> Le champion déclaré dans `reports/model_selection/champion_decision.md` est la
> configuration **à budget égal** (`n_estimators=200, subsample=0.85, reg_lambda=10,
> min_child_weight=5, colsample_bytree=0.85`).
>
> De plus, la file de revue y est remplie par le **score de désaccord**
> (`argsort(-uncertainty)[:review_n]`), méthode remplacée depuis.
>
> **À lire à la place :** `reports/uncertainty/conformal_review_routing_findings.md`,
> qui refait l'analyse sur les prédictions hors pli du **champion** et route la file par
> la règle conforme. À capacité et capture de fraude égales, le routage conforme coûte
> environ **50 fois moins de fausses alertes automatiques**.
>
> Ce document est conservé pour la traçabilité : il documente une étape réelle du
> travail, et le compromis seuil/capacité qu'il mesure reste correct *pour le modèle
> qu'il mesure*.

This is an exploratory threshold sweep using calibrated outer-fold predictions. It does not select a production threshold.

## Method

For RF and XGBoost, the outer CV uses RepeatedStratifiedKFold with 5 folds × 3 repeats. A sigmoid calibrator is fitted only inside each outer training fold (inner 2-fold CV). The reference holdout is excluded. Metrics are calculated separately in each repeat and summarized as mean ± standard deviation across the 3 repeats.

For each review-capacity scenario, the most disagreement-uncertain rows are routed to review; a probability threshold is applied to the remaining transactions. The table reports frauds caught automatically or routed to review, false automatic flags, and review workload.

## Reference operating point at probability threshold 0.5 (illustrative only)

| Model | Review capacity | Fraud recall incl. review | Missed frauds | False auto-flags / 100k | Auto-flag precision | Review rate | Frauds reviewed | Legitimate reviews |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random_forest | 0% | 0.706 ± 0.010 | 111.0 ± 3.6 | 16.6 ± 0.5 | 0.876 | 0.000 | 0.0 | 0.0 |
| random_forest | 1% | 0.869 ± 0.006 | 49.3 ± 2.1 | 0.0 ± 0.0 | 1.000 | 0.010 | 328.0 | 1942.0 |
| random_forest | 2% | 0.879 ± 0.004 | 45.7 ± 1.5 | 0.0 ± 0.0 | 1.000 | 0.020 | 331.7 | 4208.3 |
| random_forest | 5% | 0.884 ± 0.005 | 44.0 ± 2.0 | 0.0 ± 0.0 | 1.000 | 0.050 | 333.3 | 11015.7 |
| random_forest | 10% | 0.887 ± 0.008 | 42.7 ± 3.1 | 0.0 ± 0.0 | 1.000 | 0.100 | 334.7 | 22363.3 |
| xgboost | 0% | 0.814 ± 0.011 | 70.3 ± 4.0 | 24.5 ± 1.1 | 0.847 | 0.000 | 0.0 | 0.0 |
| xgboost | 1% | 0.878 ± 0.008 | 46.0 ± 3.0 | 0.0 ± 0.0 | — | 0.010 | 332.0 | 1938.0 |
| xgboost | 2% | 0.881 ± 0.011 | 45.0 ± 4.0 | 0.0 ± 0.0 | — | 0.020 | 333.0 | 4207.0 |
| xgboost | 5% | 0.881 ± 0.011 | 45.0 ± 4.0 | 0.0 ± 0.0 | — | 0.050 | 333.0 | 11016.0 |
| xgboost | 10% | 0.883 ± 0.008 | 44.3 ± 3.1 | 0.0 ± 0.0 | — | 0.100 | 333.7 | 22364.3 |

## Lecture provisoire selon l’objectif de limiter les fraudes manquées

Au seuil 0,5 sans revue, les moyennes sont de 70.3 fraudes manquées pour XGBoost et 111.0 pour RF. Avec une capacité de revue illustrative de 1 %, elles sont de 46.0 et 49.3; à 5 %, 45.0 et 44.0. XGBoost montre un léger avantage quand la revue est absente ou limitée à 1 %; à 5–10 %, les moyennes sont proches et RF est légèrement devant. Une comparaison appariée corrigée sur les mêmes 15 plis (voir `threshold_scenario_statistical_analysis.md`) trouve, sans revue, moins de FN avec XGBoost (−8,1 par pli; p Holm=0,0008), mais aussi davantage de fausses alertes automatiques (+7,9/100 000; p Holm=0,0116). À 1–10 % de revue, les différences de FN ne sont pas concluantes après correction. Ce résultat exploratoire ne désigne pas un champion de production.

## Important limits

- The 1%, 2%, 5% and 10% review capacities are scenario values, not recommendations or agreed team limits.
- Thresholds and metrics are computed from the same cross-validated predictions used to inspect the curve, so the apparent best point is optimistic. Use them to compare trade-offs and define constraints, not to claim final performance.
- Candidate hyperparameters were selected preliminarily using this same training partition; this is not an untouched generalization estimate.
- The reference holdout was excluded here, but it has already been used in earlier diagnostics. A genuinely independent evaluation still requires fresh, unseen data.
- Frauds sent to human review are counted as potentially detected for scenario calculations; this does not guarantee a reviewer will identify every one.
- The risk-management service owns approve/block/review decisions. This analysis describes candidate operating points only.
- Repeat-level threshold grid: `threshold_review_tradeoffs.csv`; mean/SD summary: `threshold_review_tradeoffs_summary.csv`; row-level out-of-fold probabilities: `calibrated_oof_predictions.csv.gz`.
