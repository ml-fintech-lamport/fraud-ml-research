# Comparaison statistique RF–XGBoost pour les scénarios de revue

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

## Méthode

Pour chacun des 15 plis appariés (5 plis × 3 répétitions), les deux modèles reçoivent exactement les mêmes lignes. Le seuil de probabilité est fixé à 0,5 pour cette analyse descriptive; on varie la capacité de revue (0/1/2/5/10 %) et on route les scores d’incertitude les plus élevés vers la revue.

Les différences XGBoost − RF sont testées avec le t-test corrigé pour CV répétée de Nadeau–Bengio (facteur 1/15 + 1/4, ddl=14). Holm est appliqué aux cinq scénarios pour chaque résultat. Les intervalles à 95 % sont Bonferroni simultanés sur ces cinq scénarios. Cohen dz est descriptif; la différence moyenne est l’effet directement interprétable.

## Fraudes manquées — résultat principal

Une différence négative signifie moins de fraudes manquées avec XGBoost.

| Revue | FN RF moyen ± écart-type | FN XGBoost moyen ± écart-type | Différence XGB−RF | IC Bonferroni 95 % | Holm p | Significatif ? |
|---:|---:|---:|---:|---:|---:|:---:|
| 0% | 22.2 ± 5.3 | 14.1 ± 4.1 | -8.1 | [-12.9, -3.4] | 0.0007848 | Oui |
| 1% | 9.5 ± 2.5 | 8.7 ± 2.8 | -0.7 | [-2.5, +1.0] | 0.9106 | Non |
| 2% | 8.5 ± 2.4 | 8.1 ± 2.9 | -0.3 | [-1.8, +1.2] | 1 | Non |
| 5% | 7.5 ± 2.3 | 7.2 ± 2.7 | -0.3 | [-2.8, +2.3] | 1 | Non |
| 10% | 6.8 ± 2.4 | 6.8 ± 2.8 | +0.0 | [-3.0, +3.0] | 1 | Non |

## Interprétation

Sans revue (0 %), XGBoost manque en moyenne 8,1 fraudes de moins que RF par pli (différence XGB−RF = −8,1; IC simultané à 95 % [−12,9; −3,4]; p ajustée de Holm = 0,0008). Dans ce scénario précis, l’écart est statistiquement concluant selon le test corrigé. En revanche, dès qu’une capacité de revue de 1 % ou plus est simulée, les différences de FN ne sont pas statistiquement concluantes après correction; les intervalles couvrent zéro. Pour les fausses alertes automatiques, sans revue, XGBoost en produit davantage que RF (différence +7,9 pour 100 000; p Holm = 0,0116). À partir de 1 % de revue, les deux modèles n’ont ici aucune fausse alerte automatique au seuil illustratif de 0,5. Cela ne désigne donc pas un champion universel : le résultat dépend du compromis opérationnel et ces scénarios restent exploratoires.

Le tableau des fausses alertes automatiques, traité comme résultat secondaire, et les tailles d’effet sont dans `threshold_scenario_statistical_tests.csv`. Les métriques sont aussi exportées par pli dans `threshold_scenario_fold_metrics.csv`.

## Limites

- Les capacités de revue sont des scénarios, pas des limites opérationnelles approuvées.
- Tous les cas frauduleux envoyés en revue sont comptés comme détectés pour cette simulation; ce n’est pas une mesure de performance humaine.
- Les hyperparamètres et seuils ont été explorés sur la même partition d’entraînement; ces résultats sont descriptifs, pas une évaluation finale indépendante.
- Le holdout de référence a déjà été consulté dans des diagnostics précédents.
