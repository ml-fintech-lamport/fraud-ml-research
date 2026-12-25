# Rebrancher la file de revue humaine sur la règle conforme

Dernière moitié de la tâche 4 : *« integrate uncertainty into the decision process …
uncertain predictions can be transferred to human review »*.

Script : `src/uncertainty/conformal_review_routing.py`
Données : `conformal_review_routing_summary.csv`, `..._folds.csv`,
`disagreement_ranking_diagnostic.csv`

---

## 1. Correction d'une affirmation que j'avais faite

J'ai écrit à plusieurs reprises que **« 93,2 % des lignes sont ex æquo »** sur le score de
désaccord, et je m'en suis servi comme argument principal contre ce score. **Ce chiffre
était un artefact de mesure.** Il venait d'un `np.round(uncertainty, 8)` appliqué avant
de compter les égalités, dans `src/calibration/calibrate_equal_budget_finalists.py` — un
arrondi que je n'avais documenté nulle part.

Mesuré sur les prédictions hors pli du champion, à précision variable :

| Précision | Valeurs distinctes | % lignes ex æquo | % de file arbitraire à 5 % de capacité |
|---|---:|---:|---:|
| float64 brut | 222 585 | **3,2 %** | **0,0 %** |
| arrondi 10 déc. | 121 181 | 64,3 % | 0,0 % |
| arrondi 8 déc. | 13 287 | 97,1 % | 0,1 % |
| arrondi 6 déc. | 2 106 | 99,3 % | 8,3 % |

**À pleine précision, le score de désaccord du champion ordonne la file sans ambiguïté.**
Mon argument initial, tel que formulé, était faux.

### Ce qui subsiste, correctement formulé

L'ordre existe, mais il n'est pas **signifiant** :

> L'écart relatif médian entre deux valeurs consécutives distinctes est de
> **5,5 × 10⁻⁷**, et **97 % des écarts sont inférieurs à 10⁻⁴ en relatif**.

Trier une file de revue là-dessus, c'est trier sur la septième décimale significative
d'une grandeur dont la médiane vaut 9,4 × 10⁻⁵. Deux transactions séparées par un tel
écart sont, pour toute décision humaine, également incertaines. La file est ordonnée, mais
l'ordre n'a pas de contenu — c'est une distinction sans différence.

### Là où le problème est bien réel : Random Forest

| Modèle | % ex æquo (pleine précision) | File arbitraire à 5 % | à 10 % |
|---|---:|---:|---:|
| **Random Forest** | **98,2 %** | **63,3 %** | **81,6 %** |
| XGBoost champion | 3,2 % | 0,0 % | 0,0 % |
| XGBoost (nov.) | 3,4 % | 0,0 % | 0,0 % |

Random Forest a de vraies égalités massives : à 10 % de capacité, **18 529 des 22 698
places sont attribuées entre des transactions que le score déclare exactement égales**,
donc par position dans le fichier. C'est un argument supplémentaire contre RF, et il
tient, lui, à pleine précision.

## 2. Un second défaut des scénarios publiés

`reports/threshold_analysis/` a été calculé avec XGBoost `n_estimators=250, max_depth=3`
— la configuration de **novembre**. Le champion est la configuration à budget égal
(`n_estimators=200, subsample=0.85, reg_lambda=10, min_child_weight=5,
colsample_bytree=0.85`).

**Les scénarios de revue publiés décrivent donc un modèle que l'équipe ne déploie pas.**
J'ai régénéré les prédictions hors pli du champion sur le même protocole partagé
(`src/uncertainty/generate_champion_oof.py`, 680 940 lignes, 220 s) pour que tout ce qui
suit porte sur le bon modèle.

## 3. La règle conforme, et comment la comparaison est tenue honnête

Une transaction part en revue quand son ensemble de prédiction est **ambigu `{0,1}`** ou
**vide `{}`**. C'est un énoncé sur la transaction, pas sur son rang face aux autres — la
file ne change donc pas quand la capacité change.

Les deux règles sont jugées sur les mêmes lignes, le même modèle, les mêmes hors-pli.
Comme le conforme produit un taux de revue en **sortie**, la méthode par seuil reçoit
**exactement cette capacité**, et son seuil est réglé pour atteindre **la même capture de
fraude**. L'écart de fausses alertes qui subsiste isole alors la règle de routage.

Les quantiles conformes sont calibrés sur une moitié des lignes (découpage 50/50
stratifié par répétition) et jugés sur l'autre.

## 4. Résultats — champion, 3 répétitions

| α_fraude | α_légitime | Revue | Capture | Manquées | **Conforme** FP/100k | **Seuil** FP/100k | Gain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0,20 | 0,0005 | 0,04 % | 84,7 % | 29,0 | 23 | 25 | 1,1× |
| 0,20 | 0,005 | 0,50 % | 87,8 % | 23,0 | **23** | 240 | **10,4×** |
| **0,20** | **0,01** | **0,98 %** | **89,1 %** | 20,7 | **23** | 374 | **16,1×** |
| **0,20** | **0,02** | **2,00 %** | **90,1 %** | 18,7 | **23** | 209 | **9,0×** |
| **0,20** | **0,05** | **5,01 %** | **92,2 %** | 14,7 | **23** | 1 151 | **49,6×** |
| 0,10 | 0,0005 | 1,43 % | 89,2 % | 20,3 | 52 | 108 | 2,1× |
| 0,10 | 0,005 | 0,96 % | 89,2 % | 20,3 | 512 | 373 | 0,73× |
| 0,05 | 0,0005 | 34,3 % | 94,7 % | 10,0 | 52 | 2 147 | 41,1× |
| 0,05 | 0,05 | 29,3 % | 94,7 % | 10,0 | 5 012 | 2 407 | 0,48× |

**Le conforme ne gagne pas partout, et il faut le dire.** Autour de α_fraude = 0,10 avec
α_légitime moyen, la méthode par seuil fait mieux (0,48× à 0,87×). Le gain est net dans
deux régimes : α_légitime très petit, et surtout **α_fraude = 0,20 avec α_légitime réglé
sur la capacité disponible**.

### La famille α_fraude = 0,20 est remarquable

Ses fausses alertes automatiques restent **constantes à 23 / 100 000** quel que soit
α_légitime, pendant que la capture monte de 84,7 % à 92,2 % et que seule la file de revue
s'allonge. Autrement dit : **α_légitime achète de la capture en volume de revue, sans
dégrader la précision des décisions automatiques.** C'est exactement le levier qu'une
équipe risque veut avoir, et le seuil ne l'offre pas — chez lui, monter la capture fait
exploser les fausses alertes.

## 5. Face aux scénarios actuellement publiés

`threshold_policy_tradeoff_report.md`, XGBoost, 5 % de capacité : capture 94,885 %,
**47 126 fausses alertes automatiques / 100 000**.

| Approche | Revue | Capture | Fausses alertes auto / 100k |
|---|---:|---:|---:|
| Seuil (publié, 5 %) | 5 % | 94,9 % | **47 126** |
| Seuil, réglé sur 92,2 % de capture | 5 % | 92,2 % | 1 151 |
| **Conforme** α_f 0,20 / α_l 0,05 | **5 %** | **92,2 %** | **23** |

À capture égale, **50 fois moins de fausses alertes**. Et la courbe coût/capture de la
méthode par seuil est brutale : passer de 92,2 % à 94,9 % de capture lui coûte un facteur
41 en fausses alertes.

**Lecture pour l'équipe risque :** les 2,7 points de capture supplémentaires du scénario
publié se paient 47 126 alertes automatiques pour 100 000 transactions — soit près d'une
transaction sur deux signalée. Ce n'est pas un réglage, c'est un changement de nature du
service.

## 6. Point de fonctionnement proposé

**α_fraude = 0,20, α_légitime = 0,02** — 2 % de revue, capture 90,1 %, 23 fausses alertes
automatiques pour 100 000, 18,7 fraudes manquées sur 189.

α_légitime se règle ensuite sur la capacité réelle de l'équipe : 0,01 → 1 %, 0,02 → 2 %,
0,05 → 5 %, la précision automatique ne bougeant pas. **Choisir α_fraude reste une
décision métier** : c'est dire publiquement combien de fraudes on accepte de laisser
passer.

## 7. Limites

- **Convention de comptage optimiste** : une fraude envoyée en revue est comptée comme
  *atteignable*, pas comme détectée. C'est la convention du rapport par seuil, conservée
  pour la comparabilité. **Le taux de détection humain n'est mesuré nulle part dans ce
  projet** — c'est la plus grosse inconnue de toute cette analyse.
- Scénarios sur les hors-pli de la partition d'entraînement, pas sur une période future.
- Le découpage conforme 50/50 divise par deux les fraudes de calibration (189 par moitié).
- La garantie conforme suppose l'échangeabilité ; `reports/validation/` montre une dérive
  légère sur 48 h.
- La capacité est traitée comme un plafond dur ; en pratique une file absorbe les pointes.
- Random Forest a été conservé dans la comparaison comme challenger ; ses chiffres sont
  dans les CSV.
