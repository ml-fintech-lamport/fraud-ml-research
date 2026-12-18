# Le modèle généralise-t-il, ou mémorise-t-il ?

**Question posée :** la fraude représente 0,17 % des transactions. Avec une classe
positive aussi rare, une validation croisée stratifiée aléatoire peut récompenser un
modèle qui *retrouve* des fraudes déjà vues plutôt qu'un modèle qui *reconnaît* une
fraude nouvelle. La validation croisée seule ne permet pas de trancher.

**Réponse courte :** les modèles généralisent. Les trois mécanismes de mémorisation
plausibles ont été mesurés séparément, et aucun n'explique la performance observée.

Script reproductible : `src/validation/generalization_protocol.py`
Résultats : `generalization_protocol_folds.csv`, `generalization_protocol_summary.csv`,
`generalization_protocol_metadata.json`

---

## 1. Ce que les données permettaient de craindre

### Doublons exacts survivant à la déduplication

Le pipeline retire les lignes strictement identiques (`drop_duplicates()` sur toutes
les colonnes, `Time` comprise) : 1 081 lignes sur 284 807. Mais `Time` n'est pas une
variable du modèle. Deux lignes qui ne diffèrent que par `Time` sont, **pour le
modèle, le même point**.

| Mesure | Valeur |
|---|---:|
| Lignes après déduplication ligne entière (pipeline actuel) | 283 726 |
| Lignes encore dupliquées sur les **features seules** | 8 063 |
| Vecteurs de features distincts apparaissant plusieurs fois | 4 383 (couvrant 12 446 lignes) |
| Parmi ces lignes dupliquées, **fraudes** | **0** |

C'est le point décisif : **aucune fraude n'a de jumeau exact.** La voie « consultation
par correspondance exacte » existe, mais elle ne concerne que la classe légitime. Elle
peut flatter marginalement l'accuracy et la spécificité ; elle ne peut pas gonfler le
rappel ni la PR-AUC, qui sont les métriques sur lesquelles le projet conclut.

### Rafales de fraudes quasi-identiques

Le risque sérieux est ailleurs. Dans ce jeu, les fraudes arrivent par rafales : une
même carte attaquée plusieurs fois en quelques minutes produit des lignes presque
identiques.

| Mesure | Valeur |
|---|---:|
| Fraudes après déduplication | 473 |
| Groupes de fraudes (composantes connexes, distance standardisée < 1,0) | 438 |
| Groupes contenant plus d'une fraude | 12 |
| Fraudes appartenant à une rafale | **47 (9,9 %)** |
| Écart médian de `Time` à l'intérieur d'une rafale | 67 s |
| Jumeaux de rafale séparés de moins d'une heure | 95,7 % |

Pour situer l'échelle : la distance médiane au plus proche voisin vaut 3,71 entre
fraudes et 2,80 dans un échantillon légitime de même taille. Les 47 fraudes en rafale
sont donc nettement plus proches entre elles que la normale.

Sous une validation croisée aléatoire en 5 plis, un membre d'une rafale a environ 80 %
de chances d'avoir son jumeau dans le pli d'entraînement. **C'est précisément le
mécanisme qui pourrait faire passer de la mémorisation pour de la prédiction.**

---

## 2. Les quatre protocoles

Mêmes données, mêmes configurations de modèles, mêmes graines ; seule la façon de
découper change.

| Protocole | Ce qu'il mesure |
|---|---|
| **A — CV aléatoire** | 5 plis stratifiés mélangés. Reproduit le protocole actuel du projet. |
| **D — CV par groupes** | `StratifiedGroupKFold` : une rafale entière reste dans le même pli. La mémorisation de rafale ne peut plus payer. |
| **C — Découpage temporel** | Fenêtre glissante sur les 48 h de `Time` : entraînement sur le passé, score sur le futur. Le seul protocole qui ressemble à l'usage réel du service. |
| **E — Étiquettes permutées** | Contrôle négatif. Les étiquettes sont mélangées : tout signal réel disparaît, mais tous les doublons, toutes les rafales et toutes les colonnes restent. |

`Time` sert à construire le protocole C et à décrire les rafales. Elle n'est **jamais**
une variable d'entrée, conformément au contrat v1.

---

## 3. Résultats — PR-AUC moyenne

| Modèle | A — CV aléatoire | D — CV par groupes | C — Temporel | E — Permuté |
|---|---:|---:|---:|---:|
| logistic_regression | 0,7134 | 0,7107 | 0,7961 | **0,00155** |
| random_forest | 0,8227 | **0,8276** | 0,7817 | **0,00155** |
| xgboost | 0,8140 | 0,8055 | 0,7920 | **0,00167** |

Prévalence de la fraude après déduplication : **0,001674**.

### Lecture

**D contre A — la mémorisation de rafale ne contribue pas.** En isolant les rafales,
Random Forest *monte* (+0,005) et XGBoost perd 0,009, soit moins que l'écart-type
entre plis (0,017–0,022). Si la performance de A reposait sur la reconnaissance de
jumeaux, D se serait effondré. Il ne bouge pas. C'était le test le plus menaçant pour
le projet, et il est passé.

**E — il n'existe aucune voie de fuite.** Étiquettes permutées : PR-AUC = 0,0016 ≈ la
prévalence (0,00167), ROC-AUC = 0,47–0,48 ≈ le hasard. Les trois modèles sont
*exactement* au niveau du hasard. C'est la preuve la plus propre disponible :
l'architecture, les doublons et les colonnes ne permettent **aucune** reconstitution de
l'étiquette. Tout ce que les modèles trouvent en protocole A est un signal réel.

**C — baisse modérée, attendue, non catastrophique.** En entraînant sur le passé et en
scorant le futur, Random Forest perd 0,041 et XGBoost 0,022 ; la régression logistique
*gagne* 0,083. L'écart-type entre fenêtres est élevé (0,077–0,099) parce que chaque
fenêtre ne contient que quelques dizaines de fraudes. Une chute de cette ampleur
correspond à une dérive de distribution ordinaire, pas à l'effondrement qu'on
observerait si le modèle ne savait que répéter.

### Écart d'optimisme entraînement / validation (protocole A)

| Modèle | PR-AUC entraînement | PR-AUC validation | Écart |
|---|---:|---:|---:|
| logistic_regression | 0,7209 | 0,7134 | 0,0075 |
| random_forest | 0,9626 | 0,8227 | **0,1399** |
| xgboost | 0,9350 | 0,8140 | **0,1210** |

Les deux modèles à arbres ajustent leurs données d'entraînement nettement mieux que la
validation. C'est l'optimisme normal d'un ensemble d'arbres, pas une preuve de
mémorisation — les protocoles D et E le confirment indépendamment. Cet écart indique
en revanche qu'il reste de la marge de régularisation : c'est un argument pour régler
`max_depth`, `min_samples_leaf` et `reg_lambda`, pas pour rejeter les modèles.

---

## 4. Conclusion à inscrire au rapport

> Trois mécanismes de mémorisation ont été testés séparément. La consultation par
> doublon exact est impossible pour la classe fraude (0 fraude dupliquée sur les
> features). La mémorisation de rafale ne contribue pas à la performance : une
> validation croisée par groupes, qui garde chaque rafale dans un seul pli, donne la
> même PR-AUC que la validation aléatoire. Le contrôle négatif à étiquettes permutées
> ramène les trois modèles exactement au niveau du hasard, ce qui exclut toute voie de
> fuite de l'étiquette. Un découpage temporel entraînant sur le passé et scorant le
> futur dégrade modérément la PR-AUC (−0,02 à −0,04 pour les modèles à arbres), ce qui
> est compatible avec une dérive de distribution ordinaire. Les modèles prédisent.

## 5. Limites

- Le protocole C ne couvre que les 48 h présentes dans ce jeu. Il mesure la séparation
  des rafales et une dérive à très court terme, **pas** une dérive de concept à long
  terme. Une vraie validation temporelle demanderait plusieurs mois de transactions.
- Chaque fenêtre temporelle contient peu de fraudes, d'où la forte variance de C.
- Le protocole D neutralise l'avantage des fraudes quasi-identiques ; il ne neutralise
  pas ce que les fraudes partagent avec les transactions légitimes qui les entourent.
- Ces protocoles comparent des **protocoles**, pas des configurations optimisées. Aucun
  ne remplace l'évaluation finale indépendante décrite dans
  `reports/evaluation/final_independent_evaluation_protocol.md`.
