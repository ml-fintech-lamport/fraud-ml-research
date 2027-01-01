# Traitement du déséquilibre des classes — décision mesurée

**Décision : le déséquilibre est traité dans la fonction de perte et corrigé par la
calibration. Les données ne sont jamais modifiées.**

Statut : décision d'ingénierie documentée et appuyée sur mesure. Elle porte sur
l'artefact champion déclaré dans `champion_decision.md` et reste, comme lui, subordonnée
à l'évaluation finale indépendante
(`reports/evaluation/final_independent_evaluation_protocol.md`).

Cette fiche existe parce que « nous n'avons pas utilisé SMOTE » n'est pas une
justification. Elle écrit ce qui a été fait, ce qui a été écarté, et sur quels chiffres.

---

## 1. Ce que contient l'artefact livré

Vérifié en ouvrant `models/fraud_xgboost_equal_budget_sigmoid_calibrated.joblib` :

```
CalibratedClassifierCV(method='sigmoid', cv=StratifiedKFold(n_splits=3, shuffle=True,
                                                            random_state=2027))
  └── XGBClassifier(scale_pos_weight=599.4761904761905,
                    n_estimators=200, learning_rate=0.1, max_depth=3,
                    min_child_weight=5, subsample=0.85, colsample_bytree=0.85,
                    reg_lambda=10.0)
```

`scale_pos_weight = 599,48` est le ratio négatifs/positifs du pli d'entraînement. Chaque
fraude pèse 599 fois une transaction légitime dans le gradient. C'est le seul mécanisme
du pipeline qui agisse sur le déséquilibre lui-même.

## 2. Les quatre mécanismes, et le rôle de chacun

| # | Mécanisme | Rôle face au déséquilibre |
|---|---|---|
| 1 | Pondération `scale_pos_weight = 599,48` | **Traite** le déséquilibre, dans la perte |
| 2 | Calibration sigmoïde, ensemble à 3 plis | **Répare** la distorsion de probabilité que la pondération provoque |
| 3 | Stratification systématique (découpage de référence et `StratifiedKFold`) | Ne traite rien ; garantit que chaque pli conserve les 0,167 %, sans quoi la mesure elle-même serait fausse |
| 4 | PR-AUC comme métrique primaire, plus MCC et Brier | **Rend le déséquilibre visible** |

Le point 4 n'est pas cosmétique. À 0,17 % de fraude, on obtient **99,83 % d'exactitude en
répondant toujours « légitime »**. Écarter l'exactitude au profit de la PR-AUC et du MCC
est une réponse au déséquilibre : celle qui empêche de se mentir sur le résultat.

## 3. Pourquoi aucun rééchantillonnage — les mesures

Protocole : 8 stratégies × 3 modèles × 5 plis stratifiés, rééchantillonnage **à
l'intérieur du pli d'entraînement uniquement**, pli de validation jamais rééchantillonné.
Propriété vérifiée dans les données et non promise : `validation_prevalence` identique
pour les 8 stratégies de chaque pli, `leakage_self_check.passed = true`.
Source : `reports/benchmarks/imbalance_strategies/`.

| Constat | Chiffre |
|---|---|
| Le sous-échantillonnage détruit la frontière de décision | −0,10 à −0,11 de PR-AUC, p = 0,007, 5 plis sur 5. En 1:1 le jeu d'entraînement tombe à 606 lignes |
| SMOTE n'apporte rien à XGBoost | 0,8360 contre 0,8452 sans rien |
| Les hybrides ne font littéralement rien | SMOTETomek donne des chiffres **identiques** à SMOTE 1:10 — mêmes 199 410 lignes et 18 128 fraudes : TomekLinks n'a retiré aucun échantillon, en 209 s par pli |
| SMOTEENN retire 264 lignes (0,13 %) et **dégrade** Random Forest | 0,8084 contre 0,8210 |
| Tout rééchantillonnage déplace le taux de base | inflation de probabilité de 4,6 à 76,2 selon la stratégie, donc recalibration obligatoire derrière |

**La variante fautive, chiffrée.** SMOTE appliqué avant le découpage donne une PR-AUC de
**1,0000, écart-type 0,0000** sur Random Forest. Ce n'est pas une performance : la
prévalence du pli de validation passe de 0,00167 à 0,5000. Cet artefact a été construit
volontairement, et c'est la raison pour laquelle la position du rééchantillonneur dans le
pipeline n'est pas un détail d'implémentation.

## 4. Pourquoi la pondération est conservée, alors que l'étude suggère de la retirer

L'étude conclut que pour XGBoost, retirer entièrement `scale_pos_weight` améliore
simultanément PR-AUC, MCC, précision, Brier et calibration (§4.2 du rapport source).
Cette recommandation **n'est pas appliquée**, pour trois raisons écrites ici afin
qu'elles soient contestables :

1. **Le résultat n'est pas établi.** 5 plis, une répétition, aucune correction pour
   comparaisons multiples. Avec n = 5 la p-value minimale atteignable par Wilcoxon est
   0,0625 : aucune comparaison de cette étude ne peut être déclarée concluante. Le
   protocole principal du projet est 5×3 avec correction de Holm.
2. **L'étude ne porte pas sur la configuration du champion.** Elle utilise la
   configuration XGBoost du benchmark à cinq modèles (`learning_rate=0.05, max_depth=4,
   reg_lambda=1.0`), pas celle réglée à budget égal, et **sans calibration**. Une
   stratégie de déséquilibre et un jeu d'hyperparamètres interagissent.
3. **L'effet le plus grave est déjà neutralisé.** L'inflation de ×5,17 attribuée à
   `class_weight` est mesurée sur le modèle **non calibré**. L'artefact livré porte la
   couche sigmoïde, et son inflation mesurée vaut **×0,92** (§6).

Le coût résiduel assumé est donc de l'ordre de −0,026 de PR-AUC, non établi
statistiquement. Changer l'artefact pour ce gain supposé imposerait de réentraîner,
recalibrer, rejouer le routage conforme et refaire l'enregistrement au registre, sur un
livrable déjà repris par le DevOps et le MLOps. **Le choix est de documenter, pas de
corriger.**

Réexamen recommandé si, et seulement si, le protocole 5×3 avec Holm est rejoué sur la
configuration du champion.

## 5. « Cost-sensitive » : par le mécanisme, pas par l'intention

`scale_pos_weight` est du cost-sensitive learning dans sa variante par pondération de la
perte. Une réserve doit accompagner cette affirmation.

La valeur 599,48 est un **ratio de fréquence des classes**, pas un coût métier. Elle
déclare implicitement qu'une fraude manquée coûte 599 fausses alertes, et par la règle de
Bayes elle équivaut à un seuil de décision de `1/(1+599,48) = 0,00167` — c'est-à-dire
exactement la prévalence. La pondération par fréquence inverse revient donc à poser « le
seuil est le taux de base ». C'est un énoncé statistique, pas une décision de gestion du
risque, et personne dans le projet n'a arbitré ce rapport de coûts.

Du cost-sensitive learning au sens propre partirait de `C_fp` et `C_fn` fournis par le
responsable risque. Sur ce jeu de données, les coûts seraient en outre **dépendants de
l'exemple** : `Amount` est une variable disponible, et la distribution des montants de
fraude est très asymétrique — médiane 9,82 €, moyenne 123,87 €, et **les 10 % de fraudes
les plus chères portent 62 % du montant total volé** (jeu dédoublonné, 473 fraudes : c'est
la base sur laquelle travaillent les scripts; le fichier brut en compte 492, d'où une
médiane de 9,25 € et une moyenne de 122,21 € qu'il ne faut pas mélanger aux précédentes). La PR-AUC traite une fraude à 9 €
et une fraude à 2 126 € comme identiques.

Ce prolongement n'est pas réalisé. Il relève du seuil, pas de la perte (§7).

## 6. Vérification sur la partition de diagnostic

`datasets/splits/simulator_holdout.csv` — 56 746 lignes, 95 fraudes, prévalence 0,167 %.

| Mesure | Valeur |
|---|---:|
| PR-AUC | 0,7913 |
| ROC-AUC | 0,9736 |
| Brier | 5,63 × 10⁻⁴ |
| Probabilité moyenne prédite | 0,00154 |
| **Inflation (moyenne prédite ÷ prévalence)** | **×0,92** |
| Au seuil 0,5 | 74 fraudes captées, **21 manquées, 15 fausses alertes** |
| Précision / rappel / MCC au seuil 0,5 | 0,831 / 0,779 / 0,804 |

Lecture : la probabilité servie signifie ce qu'elle annonce. Les deux signatures d'un
pipeline cassé par le déséquilibre sont absentes — ni probabilité moyenne décalée d'un
facteur 5 à 50, ni précision effondrée (le sous-échantillonnage 1:1 donnait 0,046).

**Limite à respecter :** cette partition a déjà servi à des diagnostics antérieurs. Ces
chiffres sont diagnostiques, et ne constituent pas une performance finale mesurée sur un
jeu resté intact.

## 7. Le point resté ouvert : le seuil

Le seuil de décision de 0,5 est la valeur par défaut de scikit-learn, pas une décision du
projet. Il est exposé par le service comme la variable d'environnement
`ML_PREDICTION_THRESHOLD` (`src/service/app.py`), donc modifiable **sans toucher ni au
modèle ni à l'artefact**.

Ce point a depuis été chiffré, dans un rapport dédié :
`reports/cost_sensitivity/cost_matrix_findings.md`. Le résultat tient en une phrase —
**le seuil 0,5 n'est optimal sur aucune partition du jeu** — et une seule conclusion
compte pour la présente fiche : le 0,5 livré n'a jamais été comparé au coût d'une fraude
manquée.

Les valeurs elles-mêmes (seuil de Bayes, plateau de seuils équivalents, surcoût du 0,5,
sensibilité au coût de revue) **ne sont volontairement pas recopiées ici**. Une version
antérieure de ce paragraphe citait des chiffres préliminaires — un seuil de Bayes à 0,024,
un surcoût de « 13 à 40 % », un optimum dit stable — qui ont tous divergé de l'analyse
finale, laquelle conclut au contraire que l'optimum exact est du bruit d'échantillonnage.
C'est exactement ce que produit la duplication d'un chiffre entre deux documents, et la
correction consiste à ne plus la pratiquer plutôt qu'à mettre les deux copies d'accord.

Le seuil n'est de toute façon pas une recommandation ML : `C_fp` doit venir du métier, et
le seuil appartient au responsable risque. Le livrable ML est la courbe et la règle, pas le point.
Voir `reports/uncertainty/conformal_review_routing_findings.md` pour les compromis en
comptes, et `reports/threshold_analysis/` (périmé, bandeau en tête) pour l'historique.

## 8. Limites de cette décision

- L'étude de déséquilibre est en 5 plis, une répétition, sans correction pour
  comparaisons multiples : ses résultats sont indicatifs, et leur force vient de la
  cohérence (5 plis sur 5 dans le même sens) plutôt que des p-values.
- Elle porte sur les configurations du benchmark et non sur celle du champion, et sur des
  modèles non calibrés.
- L'hypothèse de SMOTE est partiellement violée sur ce jeu : la distance médiane d'une
  fraude à sa plus proche fraude (3,71) dépasse celle entre lignes légitimes (2,80). Les
  fraudes sont plus dispersées que le trafic normal, ce qui explique le faible gain.
- Aucune évaluation sur un jeu indépendant intact n'a eu lieu ; §6 est un diagnostic.
- Le rapport de coûts implicite de 599:1 n'a été validé par personne côté métier.
