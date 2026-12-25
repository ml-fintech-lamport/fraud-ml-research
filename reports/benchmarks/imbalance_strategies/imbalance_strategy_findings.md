# Stratégies de déséquilibre de classes — résultats

**Question :** la fraude représente 0,17 % des transactions. Faut-il sous-échantillonner,
sur-échantillonner (SMOTE) ou combiner les deux pour corriger ce déséquilibre ?

**Réponse courte :** non — et pour le champion XGBoost, il faut même faire *moins* que ce
que fait le pipeline actuel. La pondération de classe lui coûte de la performance *et*
de la calibration.

Script : `src/benchmarking/compare_imbalance_strategies.py`
Données : `imbalance_strategy_folds.csv`, `imbalance_strategy_summary.csv`,
`imbalance_strategy_metadata.json`

---

## 1. Protocole

8 stratégies × 3 modèles × 5 plis stratifiés, sur la partition d'entraînement de
référence. La partition de test de référence n'est pas touchée.

**Le rééchantillonnage a lieu à l'intérieur du pli d'entraînement uniquement.** Dans
chaque pli : un `StandardScaler` est ajusté sur le pli d'entraînement seul, le
rééchantillonneur est appliqué à ce seul pli, le modèle est ajusté dessus, puis scoré
sur le pli de validation — qui est mis à l'échelle par le même scaler et **n'est jamais
rééchantillonné**. Aucune fraude synthétique ne peut donc dériver d'une fraude de
validation.

La propriété est vérifiable dans les données plutôt que promise : la colonne
`validation_prevalence` vaut **0,001652 pour les 8 stratégies de chaque pli**, et
`leakage_self_check.passed = true` dans les métadonnées l'atteste.

**Mise à l'échelle avant rééchantillonnage.** SMOTE et les nettoyeurs hybrides classent
les voisins par distance euclidienne. Sur colonnes brutes, `Amount` (des milliers)
écrase `V1`–`V28` (échelle unitaire) et les fraudes synthétiques seraient interpolées
presque uniquement le long de `Amount`. Les arbres sont insensibles à une transformation
affine par variable, donc cette mise à l'échelle ne coûte rien à RF ni à XGBoost.

---

## 2. Qualité de détection (PR-AUC, moyenne sur 5 plis)

| Stratégie | Régression log. | Random Forest | XGBoost |
|---|---:|---:|---:|
| **aucune** | 0,7530 | 0,8210 | **0,8452** |
| **class_weight** *(pipeline v1 actuel)* | 0,7406 | 0,8155 | 0,8196 |
| sous-éch. 1:10 | 0,6861 | 0,7458 | 0,7733 |
| sous-éch. 1:1 | 0,6463 | 0,7183 | 0,7337 |
| **SMOTE 1:10** | 0,7561 | **0,8449** | 0,8360 |
| SMOTE 1:1 | 0,7421 | 0,8237 | 0,8048 |
| SMOTEENN (hybride) | **0,7572** | 0,8084 | 0,8206 |
| SMOTETomek (hybride) | 0,7561 | **0,8449** | 0,8360 |

### Différences appariées, variance corrigée Nadeau–Bengio

| Comparaison | Différence | p corrigée | Plis gagnés |
|---|---:|---:|:---:|
| XGBoost : aucune − class_weight | **+0,0256** | **0,039** | **5/5** |
| RF : SMOTE 1:10 − aucune | +0,0239 | 0,059 | **5/5** |
| RF : SMOTE 1:10 − class_weight | +0,0294 | 0,151 | 4/5 |
| XGBoost : aucune − SMOTE 1:10 | +0,0092 | 0,459 | 4/5 |
| RF : SMOTEENN − aucune | −0,0126 | 0,506 | 3/5 |
| XGBoost : aucune − sous-éch. 1:1 | **+0,1115** | **0,007** | **5/5** |
| RF : aucune − sous-éch. 1:1 | **+0,1027** | **0,007** | **5/5** |

**Limite statistique à respecter :** 5 plis, et ces comparaisons ne portent **aucune
correction pour comparaisons multiples**. Avec n = 5, la p-value minimale atteignable par
Wilcoxon est 0,0625 : aucune de ces comparaisons ne peut être déclarée concluante par ce
test. Les résultats sont donc **indicatifs**, et leur force vient surtout de la
cohérence (5 plis sur 5 dans le même sens) plutôt que de la p-value. Avant d'en faire
une décision définitive, rejouer sur le protocole 5×3 avec correction de Holm.

---

## 3. Le prix caché : la calibration

Le service renvoie une **probabilité**, et le service risque décide à partir d'elle.
Une stratégie qui gagne en détection mais fausse la probabilité n'est pas un gain ici.

Inflation = probabilité moyenne prédite ÷ prévalence réelle. **1,0 est correct.**

| Stratégie | Régression log. | Random Forest | XGBoost |
|---|---:|---:|---:|
| **aucune** | **0,98** | **1,01** | **0,98** |
| class_weight | 43,2 | **1,38** | 5,17 |
| sous-éch. 1:10 | 9,5 | 12,8 | 7,6 |
| **sous-éch. 1:1** | 49,0 | **76,2** | 46,9 |
| SMOTE 1:10 | 8,9 | 4,72 | 4,61 |
| SMOTE 1:1 | 43,7 | 8,67 | 16,2 |
| SMOTEENN | 9,0 | 4,93 | 4,68 |
| SMOTETomek | 8,9 | 4,72 | 4,61 |

Un Random Forest sous-échantillonné 1:1 annonce une probabilité **76 fois** supérieure au
risque réel. Toute stratégie de rééchantillonnage déplace le taux de base auquel le
modèle est ajusté ; il faut donc recalibrer derrière, et cette recalibration est une
étape supplémentaire à justifier et à valider.

---

## 4. Trois conclusions

### 4.1 Le sous-échantillonnage est à écarter

Il coûte 10 à 11 points de PR-AUC (p = 0,007, 5 plis sur 5), et c'est la seule
conclusion de cette étude qui soit nette sur le plan statistique. La raison est
mécanique : les 181 000 transactions normales sont précisément ce qui enseigne au modèle
à quoi ressemble la normalité. En jeter 99 % détruit la frontière de décision. Le
sous-échantillonnage 1:1 réduit le jeu d'entraînement à **606 lignes**.

### 4.2 Pour XGBoost, le pipeline v1 fait trop

C'est le résultat le plus exploitable de cette étude. Retirer entièrement
`scale_pos_weight` améliore **tout en même temps** :

| Mesure @0,5 | class_weight *(actuel)* | aucune | Effet |
|---|---:|---:|---|
| PR-AUC | 0,8196 | **0,8452** | +0,0256 |
| MCC | 0,6637 | **0,8575** | +0,194 |
| Précision | 0,5123 | **0,9399** | +0,428 |
| Brier | 1,5 × 10⁻³ | **4,4 × 10⁻⁴** | ÷3,4 |
| Inflation de probabilité | 5,17 | **0,98** | corrigée |
| Rappel | **0,8624** | 0,7856 | −0,077 |

Le seul recul est le rappel au seuil 0,5. Or ce seuil est un **paramètre métier libre**,
pas une propriété du modèle : avec des probabilités désormais correctement calibrées,
abaisser le seuil pour retrouver du rappel est un choix **principe** et non un
rattrapage. C'est précisément l'inverse de la situation actuelle, où `scale_pos_weight`
gonfle les probabilités d'un facteur 5 et où le seuil 0,5 devient arbitraire.

**À vérifier avant adoption :** rejouer sur le protocole 5×3 avec correction de Holm,
puis recalibrer et refaire les scénarios de seuil et de revue de
`reports/threshold_analysis/`.

### 4.3 Le rééchantillonnage hybride ne fait rien ici — c'est démontré

SMOTETomek produit **exactement** les mêmes chiffres que SMOTE 1:10, sur les trois
modèles et les cinq plis. Ce n'est pas une coïncidence : le jeu rééchantillonné compte
**199 410 lignes et 18 128 fraudes dans les deux cas**. TomekLinks n'a retiré **aucun**
échantillon, en **209 secondes** de calcul par pli.

Autrement dit : après SMOTE, il n'existe dans ce jeu aucune paire de plus proches
voisins mutuels de classes opposées. Les frontières entre classes sont déjà nettes, et
le nettoyage Tomek n'a rien à nettoyer.

SMOTEENN, lui, retire quelque chose — 264 lignes, soit 0,13 % — et **dégrade** Random
Forest (0,8084 contre 0,8210). Le nettoyage par plus proches voisins édités supprime des
points utiles près de la frontière.

**Conclusion : les stratégies hybrides coûtent environ 3,5 minutes de calcul par pli et
n'apportent rien sur ce jeu de données.** C'est une mesure, pas une opinion.

---

## 5. La variante fautive, chiffrée

Pour quantifier l'erreur la plus répandue dans la littérature appliquée, le script
inclut `--with-leaky-demo` : SMOTE appliqué à **toute la partition avant le découpage**.
Des fraudes synthétiques interpolées à partir d'une fraude se retrouvent alors des deux
côtés du découpage.

| Modèle | Protocole correct | **Variante fautive** |
|---|---:|---:|
| Régression logistique | 0,7530 | 0,9946 |
| **Random Forest** | 0,8210 | **1,0000** |
| XGBoost | 0,8452 | 0,9998 |

**Random Forest atteint un score parfait de 1,0000, écart-type 0,0000.** Un résultat
parfait, et intégralement faux. Deux signaux le trahissent, et tous deux figurent dans
les sorties : la prévalence du pli de validation passe de 0,00167 à **0,5000**, et
l'écart-type entre plis tombe à zéro.

C'est pourquoi la position du rééchantillonneur dans le pipeline n'est pas un détail
d'implémentation. Un résultat publié à 0,99 de PR-AUC sur ce jeu de données doit d'abord
être soupçonné de venir de là.

*Note de lecture : la colonne d'inflation de probabilité vaut 1,0 pour cette variante,
ce qui n'a aucun sens — la prévalence de référence est elle-même truquée. Cette ligne ne
doit être lue que pour la PR-AUC.*

---

## 6. Recommandation

> **Décision prise sur la base de ce rapport :**
> `reports/model_selection/imbalance_handling_decision.md`. Le rééchantillonnage est
> écarté comme recommandé ici. Le retrait de la pondération pour XGBoost (§4.2) est en
> revanche **non appliqué** — la fiche écrit pourquoi : résultat non établi sur 5 plis,
> étude menée sur la configuration du benchmark et non sur celle du champion, et effet de
> calibration déjà neutralisé par la couche sigmoïde de l'artefact livré.

**Conserver le pipeline v1 sans rééchantillonnage**, et étudier le retrait de la
pondération de classe pour XGBoost (§4.2).

| Modèle | Recommandation | Raison |
|---|---|---|
| **XGBoost** (champion) | aucune pondération, aucun rééchantillonnage | meilleur sur PR-AUC, MCC, Brier et calibration simultanément |
| **Random Forest** (challenger) | pondération conservée ; SMOTE 1:10 envisageable | +0,024 de PR-AUC, mais inflation de 1,4 à 4,7 — recalibration obligatoire |
| Tous | **jamais de sous-échantillonnage** | −0,10 de PR-AUC, p = 0,007 |
| Tous | **pas d'hybride** | résultat identique à SMOTE, 209 s par pli |

La décision « pas de SMOTE en v1 », jusqu'ici documentée comme un choix, est désormais
**mesurée**. C'est la différence entre « nous n'avons pas utilisé SMOTE » et « nous avons
comparé huit stratégies sur cinq plis, en voici les chiffres et le raisonnement ».

## 7. Limites

- 5 plis, une seule répétition ; le protocole principal du projet en utilise 5×3.
- Aucune correction pour comparaisons multiples ; avec n = 5 aucune comparaison ne peut
  être concluante par Wilcoxon. Les résultats sont indicatifs.
- Configurations de modèles figées à celles du benchmark. Une stratégie et un jeu
  d'hyperparamètres interagissent : le classement pourrait changer après réglage.
- SMOTE interpole entre voisins minoritaires. Dans ce jeu, la distance médiane d'une
  fraude à sa plus proche fraude (3,71) **dépasse** celle entre lignes légitimes (2,80) :
  les fraudes sont plus dispersées que le trafic normal, donc l'hypothèse de SMOTE — que
  la classe minoritaire forme une variété où l'on peut interpoler — est partiellement
  violée ici. Cela explique pourquoi le gain est faible et dépend du modèle.
- Probabilités non calibrées ; l'inflation mesure l'ampleur du décalage, pas ce qu'une
  recalibration parviendrait à rattraper.
