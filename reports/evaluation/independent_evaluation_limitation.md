# Limite : aucune évaluation finale indépendante n'a eu lieu

**Énoncé, sans atténuation : ce dossier ne contient aucune mesure de performance sur un
jeu de données resté intact. Aucun de ses chiffres ne peut être présenté comme la
performance finale du modèle.**

Cette note dit ce que cette limite implique, et ce qu'elle n'implique pas. Le protocole à
suivre le jour où un jeu neuf sera disponible est dans
`final_independent_evaluation_protocol.md`; il n'est pas répété ici.

---

## 1. Ce que sont réellement les chiffres du dossier

| Source | Nature |
|---|---|
| Benchmark à 5 modèles, validation statistique, réglage à budget égal | validation croisée 5×3 **sur la partition d'entraînement** |
| Prédictions hors pli du champion, routage conforme, matrice de coûts | hors pli **sur la partition d'entraînement** |
| Calibration, PR-AUC 0,7913, Brier, ECE, matrice de confusion au seuil 0,5 | mesurés **sur la partition de test de référence**, déjà consultée |

Les premiers sont des estimations de généralisation obtenues par rééchantillonnage, et
c'est leur usage correct. Les derniers portent le vrai problème, traité en §2.

## 2. La partition de test de référence n'est plus un jeu de test

`datasets/splits/simulator_holdout.csv` — 56 746 lignes, 95 fraudes, prévalence 0,167 % —
**est** la partition de test de référence : même découpage stratifié, `test_size=0.20`,
`random_state=42`. Ce n'est pas une seconde partition réservée.

Inventaire de ce qui l'a scorée :

| Ce qui l'a utilisée | Pour quoi |
|---|---|
| `src/training/train_baseline.py` | matrice de confusion de la régression logistique de référence |
| `src/calibration/calibrate_xgboost.py` | diagnostic de calibration de novembre |
| `src/calibration/calibrate_equal_budget_finalists.py` | **comparaison sigmoïde contre isotonique** : PR-AUC, Brier, ECE |
| `src/uncertainty/conformal_prediction.py` | jeu de contrôle de la garantie de couverture |
| `src/data/export_devops_deliverables.py` | les 200 charges utiles d'exemple en sont tirées |
| `src/evaluation/champion_fingerprint.py` | empreinte de prédiction, sur ces 200 charges |
| `src/calibration/calibrate_random_forest.py` | même diagnostic pour Random Forest (bloc `reference_holdout`) |
| `src/calibration/analyze_calibrated_model.py` | analyse du Random Forest calibré, **et seuil d'incertitude illustratif tiré de cette partition** |
| `src/calibration/analyze_calibrated_xgboost.py` | idem pour XGBoost |
| `src/statistics/analyze_cost_matrix.py --with-holdout` | vue hors échantillon de la matrice de coûts (arrive avec `reports/cost_sensitivity/`) |

À quoi s'ajoutent deux usages qui ne la scorent pas mais en tirent des lignes publiées :
`src/data/export_devops_deliverables.py` en extrait les 200 charges utiles, et
`src/evaluation/champion_fingerprint.py` calcule l'empreinte sur ces 200.

**Et, pour être juste, trois scripts construisent le même découpage et jettent la
partition** sans jamais la lire : `src/benchmarking/tune_xgboost.py`,
`src/benchmarking/validate_xgboost_tuned.py` et `src/benchmarking/benchmark_models.py`.
Le réglage des hyperparamètres, en particulier, n'a pas vu cette partition : il travaille
sur 30 % de la partition d'entraînement. C'est le point qui aurait été le plus grave, et
il est propre.

### Le point décisif

Plusieurs de ces usages sont des diagnostics, et un diagnostic répété suffit déjà à user un
jeu de test. Mais deux usages vont plus loin : **les critères 4 et 5 de la règle de
départage du champion sont mesurés sur cette partition**
(`reports/model_selection/champion_decision.md`). Le critère 4 — rappel au point de
fonctionnement — est explicitement lu « sur les artefacts calibrés, partition de
référence », et le critère 5 — exploitabilité de l'incertitude — annonce « sur 56 746
lignes du holdout », c'est-à-dire cette partition nommément et en entier. Ce sont eux qui
désignent le champion.

Une version antérieure de cette note attribuait ce rôle au critère 3, la calibration. C'est
faux, et la règle le dit elle-même : *« ce critère a changé de camp et ne départage
plus »*. Le critère 3 ne disqualifie personne. L'erreur affaiblissait l'argument, puisque
les deux critères qui tranchent réellement sont précisément ceux qui se lisent sur cette
partition.

Autrement dit, cette partition n'a pas seulement été regardée : **elle a participé à une
décision de sélection**. C'est ce qui la disqualifie définitivement comme jeu de test
final, et pas seulement le nombre de fois qu'on l'a ouverte.

## 3. Ce que cette limite n'est pas

Il faut être aussi précis dans un sens que dans l'autre, sinon la note se retourne contre
le dossier.

- **Ce n'est pas une fuite de données.** La partition n'a jamais servi à ajuster ni à
  calibrer un modèle. Tous les scripts concernés ajustent sur `X_train` et ne font que
  scorer le holdout. Il n'y a aucune contamination de l'apprentissage.
- **Ce n'est pas une invalidation des résultats.** La validation croisée 5×3, les tests de
  Friedman et Wilcoxon avec correction de Holm, la correction de variance de
  Nadeau–Bengio, la garantie conforme : tout cela reste valide pour ce que ces méthodes
  mesurent, c'est-à-dire **comparer des candidats entre eux**.
- **Ce n'est pas un oubli.** Le protocole était écrit avant que la question ne se pose, et
  les rapports concernés portent déjà la réserve. Ce qui manque est **une donnée**, pas
  une procédure.

Le biais réel est un biais de sélection et de publication : à force de choisir en
regardant la même partition, les chiffres qu'elle produit sont optimistes d'une quantité
inconnue et non mesurable depuis l'intérieur du dossier.

## 4. Ce qui se dit, et ce qui ne se dit pas

| On peut affirmer | On ne peut pas affirmer |
|---|---|
| « XGBoost et Random Forest sont statistiquement indiscernables sur la PR-AUC, p de Holm = 1,00 » | « le modèle atteint 0,7913 de PR-AUC » sans la qualifier |
| « le champion a été choisi par une règle de départage déclarée » | « le champion est le meilleur modèle » |
| « la probabilité servie est calibrée : moyenne prédite 0,00154 contre prévalence 0,00167 » | « le modèle manquera 21 fraudes sur 95 en production » |
| « sur la partition de diagnostic, le seuil 0,5 coûte 32 % de trop » (`reports/cost_sensitivity/`) | « changer le seuil économisera 32 % » |
| « le modèle prédit, il ne mémorise pas : trois protocoles le montrent » | « voici la performance du modèle » |

La formule à employer partout, dans le rapport comme à l'oral : **« mesuré sur la
partition de diagnostic, qui a déjà été consultée ; ce n'est pas une performance
finale »**.

## 5. Ce qui lèverait la limite

Un jeu de transactions neuf, aux mêmes variables (`V1`–`V28`, `Amount`), isolé du
développement, de préférence postérieur dans le temps — et le gel préalable du modèle, du
seuil et des critères d'acceptation avant d'en ouvrir les étiquettes. La procédure
complète, y compris ce qu'il faut consigner avant ouverture, est dans
`final_independent_evaluation_protocol.md`.

**Si aucune donnée neuve n'est disponible, il n'y a pas de rattrapage méthodologique.** On
ne récupère pas un jeu de test en se promettant de ne plus le regarder. La seule réponse
correcte est de déclarer la limite, ce que fait cette note, et de garder le modèle au
statut de candidat — ce que fait déjà l'alias `champion-candidate`, qui ne porte aucun
stade de production.

## 6. Conséquence sur le statut du modèle

Elle est déjà appliquée et doit le rester :

- l'alias enregistré est `champion-candidate`, approuvé pour l'intégration et les tests de
  charge, **pas pour la production** (`approved_for_production: "no"` dans les tags du
  registre) ;
- aucun seuil métier n'a été arbitré avec le responsable risque ;
- aucun stade MLflow n'est positionné.

Ces trois points ne sont pas de la prudence rhétorique : ils sont la conséquence directe
de cette note.
