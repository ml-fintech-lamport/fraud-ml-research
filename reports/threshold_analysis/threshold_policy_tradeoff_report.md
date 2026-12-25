# Tableau de compromis des seuils et de la revue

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

## Comment lire ce tableau

Chaque ligne correspond à un seuil de probabilité et à une capacité de revue. Le modèle envoie à la revue les transactions les plus incertaines selon le score de désaccord déjà calculé; il applique ensuite le seuil aux autres. Une fraude envoyée en revue est comptée comme potentiellement détectée, donc la capture affichée est une simulation idéale de la revue humaine.

La capture, les fraudes manquées, les fausses alertes automatiques et le nombre de dossiers en revue sont des moyennes sur les trois répétitions. Chaque répétition couvre l’ensemble des 226 980 lignes d’entraînement en prédictions hors pli (les cinq plis réunis); les comptes sont donc des scénarios sur cette partition, pas des comptes garantis sur une future période réelle. Aucun seuil ni capacité n’est recommandé ou fixé.

La grille complète contient 2,210 seuils/scénarios. La frontière de Pareto conserve les choix non dominés quand on cherche simultanément à réduire les fraudes manquées, les fausses alertes automatiques et les revues de transactions légitimes; elle contient 662 lignes.

## Exemples proches d’une capture simulée de 95 %

Ces exemples illustrent le coût associé à une cible de capture; la cible de 95 % est un repère de lecture, pas une exigence métier. Pour chaque modèle/capacité, la ligne sélectionnée est celle dont la moyenne de capture est la plus proche de 95 %.

| Modèle | Revue max simulée | Seuil | Capture moyenne | Fraudes manquées | Fausses alertes auto / 100k | Dossiers en revue | Revues légitimes |
|---|---:|---:|---:|---:|---:|---:|---:|
| random_forest | 0% | 0.000377315 | 95.062% | 18.7 | 55139.2 | 0 | 0 |
| random_forest | 1% | 0.000377315 | 95.062% | 18.7 | 54331.8 | 2270 | 1942 |
| random_forest | 2% | 0.000377315 | 95.062% | 18.7 | 53364.3 | 4540 | 4208 |
| random_forest | 5% | 0.000381616 | 94.797% | 19.7 | 45030.7 | 11349 | 11016 |
| random_forest | 10% | 0.000381616 | 94.974% | 19.0 | 41697.7 | 22698 | 22363 |
| xgboost | 0% | 0.000260764 | 94.885% | 19.3 | 49341.9 | 0 | 0 |
| xgboost | 1% | 0.000260764 | 94.885% | 19.3 | 48598.6 | 2270 | 1938 |
| xgboost | 2% | 0.000260764 | 94.885% | 19.3 | 48134.9 | 4540 | 4207 |
| xgboost | 5% | 0.000260764 | 94.885% | 19.3 | 47125.7 | 11349 | 11016 |
| xgboost | 10% | 0.000260764 | 95.062% | 18.7 | 45457.5 | 22698 | 22364 |

## Fichiers détaillés

- `threshold_policy_tradeoff_grid.csv` : toutes les combinaisons observées de seuil, modèle et capacité.
- `threshold_policy_pareto_front.csv` : choix non dominés selon fraudes manquées, fausses alertes et volume de revues légitimes.
- `threshold_policy_recall_target_scenarios.csv` : lignes les plus proches de 90 %, 95 % et 99 % de capture simulée pour chaque modèle/capacité.

## Limites

- La capacité de revue est un pourcentage de transactions du pli, pas une capacité opérationnelle validée.
- Les cas en revue sont supposés détectés pour calculer une borne idéale; le taux de détection humain réel est inconnu.
- Le choix des seuils s’appuie sur des prédictions hors pli issues du même jeu d’entraînement et sur des modèles déjà explorés; ces tableaux servent à comparer les compromis, pas à annoncer une performance finale.
- Le jeu de référence a déjà été consulté dans des diagnostics antérieurs; une évaluation finale indépendante reste nécessaire.
