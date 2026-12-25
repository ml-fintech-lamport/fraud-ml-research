# Analyse statistique du benchmark répété

## Protocole

- Métrique primaire : `pr_auc_average_precision` (Average Precision / PR-AUC), choisie car la fraude est très minoritaire.
- Comparaisons appariées sur les mêmes 5 plis × 3 répétitions (15 différences par paire).
- Test pairwise : t-test corrigé pour CV répétée (variance corrigée de Nadeau–Bengio), avec facteur `1/n + n_test/n_train = 1/15 + 1/4` et 14 degrés de liberté.
- Correction de Holm sur les 10 paires de modèles pour chaque métrique; les métriques secondaires restent exploratoires.
- IC simultanés à 95 % conservateurs par Bonferroni sur les 10 paires. `Cohen dz` est donné comme taille d’effet descriptive non corrigée; la différence moyenne en points de métrique est l’effet le plus interprétable.
- Analyse principale : test t apparié corrigé pour plis répétés. Les tests Friedman/Wilcoxon complémentaires sont présentés plus bas à titre nominal, car les 15 blocs restent dépendants.

## Moyennes CV

| Modèle | PR-AUC moyenne | ROC-AUC | MCC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| random_forest | 0.8210 | 0.9488 | 0.8202 | 0.8841 | 0.7627 | 0.8175 |
| xgboost | 0.8144 | 0.9808 | 0.6656 | 0.5174 | 0.8615 | 0.6439 |
| logistic_regression | 0.7424 | 0.9821 | 0.2273 | 0.0587 | 0.9100 | 0.1102 |
| linear_svm | 0.7399 | 0.9820 | 0.2503 | 0.0713 | 0.9030 | 0.1320 |
| mlp | 0.7384 | 0.9725 | 0.2856 | 0.0964 | 0.8872 | 0.1726 |

## Pairwise results for the primary metric

Positive difference means model A has greater PR-AUC than model B.

| Model A | Model B | Difference | Cohen dz* | Bonferroni 95% CI | p | Holm p | Significant after Holm? |
|---|---|---:|---:|---:|---:|---:|:---:|
| logistic_regression | xgboost | -0.0720 | -3.585 | [-0.1095, -0.0344] | 1.735e-05 | 0.0001735 | Yes |
| logistic_regression | random_forest | -0.0786 | -3.124 | [-0.1257, -0.0315] | 7.137e-05 | 0.0006423 | Yes |
| linear_svm | xgboost | -0.0744 | -2.607 | [-0.1279, -0.0210] | 0.000387 | 0.002981 | Yes |
| linear_svm | random_forest | -0.0811 | -2.619 | [-0.1391, -0.0231] | 0.0003726 | 0.002981 | Yes |
| mlp | random_forest | -0.0826 | -1.467 | [-0.1881, +0.0228] | 0.02073 | 0.1099 | No |
| mlp | xgboost | -0.0759 | -1.502 | [-0.1706, +0.0187] | 0.01832 | 0.1099 | No |
| linear_svm | logistic_regression | -0.0025 | -0.117 | [-0.0422, +0.0373] | 0.8388 | 1 | No |
| linear_svm | mlp | +0.0015 | +0.039 | [-0.0717, +0.0747] | 0.9461 | 1 | No |
| logistic_regression | mlp | +0.0040 | +0.078 | [-0.0919, +0.0999] | 0.8918 | 1 | No |
| random_forest | xgboost | +0.0067 | +0.453 | [-0.0209, +0.0342] | 0.4339 | 1 | No |

## Interprétation et limites

Ces tests comparent les configurations initiales, pas des modèles réglés de manière identique. Ils tiennent approximativement compte de la dépendance des plis par la correction de variance, mais n’éliminent pas la dépendance ni le biais possible lié au choix des modèles après observation des résultats. Ils ne remplacent pas un test final indépendant.

La PR-AUC moyenne la plus élevée seule ne suffit pas à déclarer un champion. Au seuil descriptif 0,5, les compromis precision/recall diffèrent fortement; le seuil métier et les coûts de fraude/fausse alerte doivent être décidés sur validation. Les probabilités ne sont pas calibrées dans ce benchmark; Brier n’est donc pas utilisé pour classer ces modèles.

Les tests sur ROC-AUC, MCC, F1, precision, recall et accuracy sont dans le CSV avec correction Holm par métrique et restent exploratoires. L’interprétation principale ci-dessus porte uniquement sur la métrique primaire.

Détails par paire et métrique : `reports/statistics/benchmark_pairwise_tests.csv`.

## Analyse complémentaire demandée : Friedman et Wilcoxon

Les tests ci-dessous complètent le test t apparié corrigé de Nadeau–Bengio déjà présenté plus haut; ils ne le remplacent pas. Pour répondre au cahier des charges, les 15 plis appariés (5 plis × 3 répétitions) sont utilisés comme blocs de comparaison entre les cinq modèles. Friedman est appliqué à chaque métrique; les comparaisons post-hoc utilisent Wilcoxon apparié avec correction de Holm sur les 10 paires, séparément par métrique. Les sept tests omnibus Friedman reçoivent aussi une correction de Holm. Kendall W mesure l’effet omnibus; la différence médiane et la corrélation rang-bisériale résument les effets pairwise.

**Limite d’interprétation :** ces rangs et p-values sont nominaux, car les plis et répétitions partagent les mêmes observations et leurs ensembles d’entraînement se recouvrent. Le test corrigé déjà rapporté reste l’analyse qui tient explicitement compte de cette dépendance. Avec un seul jeu de données, ni cette analyse ni la précédente ne remplacent une évaluation finale indépendante.

Pour la métrique primaire PR-AUC, Friedman donne Q=45.4933, p=3.139e-09, p Holm inter-métriques=6.279e-09, Kendall W=0.7582.

### Wilcoxon post-hoc pour la PR-AUC

Une différence médiane positive signifie que le modèle A a une PR-AUC supérieure au modèle B.

| Modèle A | Modèle B | Différence médiane | Rang-bisérial | p nominale | p Holm | Concluant après Holm ? |
|---|---|---:|---:|---:|---:|:---:|
| linear_svm | xgboost | -0.0663 | -1.000 | 6.104e-05 | 0.0006104 | Oui |
| linear_svm | random_forest | -0.0744 | -1.000 | 6.104e-05 | 0.0006104 | Oui |
| logistic_regression | xgboost | -0.0631 | -1.000 | 6.104e-05 | 0.0006104 | Oui |
| logistic_regression | random_forest | -0.0669 | -1.000 | 6.104e-05 | 0.0006104 | Oui |
| mlp | random_forest | -0.0719 | -1.000 | 6.104e-05 | 0.0006104 | Oui |
| mlp | xgboost | -0.0731 | -1.000 | 6.104e-05 | 0.0006104 | Oui |
| random_forest | xgboost | +0.0044 | +0.517 | 0.08325 | 0.333 | Non |
| linear_svm | mlp | -0.0027 | -0.167 | 0.5995 | 1 | Non |
| logistic_regression | mlp | -0.0004 | -0.100 | 0.7615 | 1 | Non |
| linear_svm | logistic_regression | -0.0059 | -0.250 | 0.4212 | 1 | Non |

Les résultats complets pour toutes les métriques figurent dans `benchmark_friedman_results.csv` et `benchmark_wilcoxon_pairwise.csv`. Les IC simultanés à 95 % et les tailles d’effet Cohen dz de l’analyse corrigée sont conservés dans `benchmark_pairwise_tests.csv`; les deux méthodes sont présentées séparément et ne doivent pas être mélangées comme si elles provenaient du même test.
