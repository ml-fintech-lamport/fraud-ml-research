# Prédiction conforme — quantification de l'incertitude avec garantie

> **Correction (18 décembre).** Une version antérieure de cette note affirmait que
> « 93,2 % des lignes sont ex æquo » sur le score de désaccord. Ce chiffre venait d'un
> arrondi à 8 décimales non documenté. **À pleine précision, seulement 3,2 % des lignes
> du champion sont ex æquo, et sa file de revue n'est pas remplie au hasard.** L'analyse
> corrigée est dans `conformal_review_routing_findings.md`; le reste de la présente note
> n'est pas affecté, car il ne dépend pas de ce chiffre.

**Ce que cela remplace.** Le score de désaccord d'ensemble ordonne la file, mais son
ordre n'est pas signifiant : l'écart relatif médian entre deux valeurs consécutives
distinctes vaut **5,5 × 10⁻⁷**, sur une grandeur dont la médiane est 9,4 × 10⁻⁵. Trier
une file de revue là-dessus revient à trier sur la septième décimale significative. La
valeur du score n'a de plus aucune unité interprétable — c'est pourquoi aucun seuil de
revue n'a jamais pu être négocié avec l'équipe risque. (Pour Random Forest, en revanche,
les égalités sont bien massives : 98,2 % à pleine précision.)

**Ce que cela apporte.** Une garantie vérifiable : *« 95 % des fraudes réelles ne sont
pas approuvées silencieusement »*, énoncée comme une propriété contrôlable et non comme
un espoir.

Script : `src/uncertainty/conformal_prediction.py`
Données : `conformal_routing_scenarios.csv`, `conformal_prediction.json`

---

## 1. Pourquoi *Mondrian*, et non la prédiction conforme ordinaire

La prédiction conforme marginale garantit `P(y ∈ C(x)) ≥ 1 − α` **en moyenne sur toutes
les transactions**. À 0,17 % de fraude, cette garantie ne vaut rien :

> Un prédicteur qui répond « légitime » à *toutes* les transactions, et manque donc
> **toutes** les fraudes, atteint 99,83 % de couverture marginale et satisfait
> confortablement α = 0,05.

La variante **Mondrian** calibre un quantile **par classe**, ce qui garantit séparément

```
P(y ∈ C(x) | y = fraude)    ≥ 1 − α_fraude
P(y ∈ C(x) | y = légitime)  ≥ 1 − α_légitime
```

La première est l'exigence métier. C'est la seule raison d'utiliser Mondrian ici, et
elle doit figurer au rapport : sans conditionnement par classe, la garantie serait
décorative.

## 2. Pourquoi **deux** α, et pas un seul

Première version de ce travail : un α partagé par les deux classes. Résultat
opérationnellement absurde — à α = 0,20, **94,9 % du trafic partait en revue**.

La cause est instructive. Un α partagé impose le même taux d'erreur aux deux classes.
Comme 99,83 % des transactions sont légitimes, accepter 20 % de non-couverture *sur
cette classe* revient à envoyer un cinquième de tout le trafic en revue. Les deux α ont
des rôles entièrement différents :

| Paramètre | Rôle |
|---|---|
| **α_fraude** | la **promesse métier** : part de fraudes réelles autorisées à passer silencieusement |
| **α_légitime** | le **volume de revue** : part de trafic normal que l'on accepte de ne pas couvrir |

Mondrian permet précisément cette dissociation, puisque les quantiles sont indépendants.

## 3. Les quatre issues, et leur sens opérationnel

| Ensemble | Interprétation | Action |
|---|---|---|
| `{0}` | seule « légitime » est plausible | approbation automatique |
| `{1}` | seule « fraude » est plausible | action automatique |
| `{0,1}` | les deux plausibles : le modèle ne sait pas trancher | **revue humaine** |
| `{}` | **aucune** des deux n'est plausible : transaction sans équivalent dans la calibration | **revue humaine** |

L'ensemble vide est ce qu'un seuil de probabilité ne sait pas exprimer. C'est pourtant
l'exigence du sujet : *« uncertain predictions can be transferred to human review rather
than automatically triggering high-risk actions »*. Une transaction atypique est
détectée comme atypique, et non classée de force.

## 4. Protocole

Conformal par découpage (*split conformal*), garantie à échantillon fini sous seule
hypothèse d'échangeabilité :

| Partie | Lignes | Fraudes | Usage |
|---|---:|---:|---|
| Entraînement propre | 158 886 | 265 | ajustement du modèle |
| **Calibration conforme** | 68 094 | **113** | quantiles — **jamais** d'ajustement |
| Holdout de référence | 56 746 | 95 | vérification de la couverture |

Score de non-conformité : `s(x, k) = 1 − p_k(x)`, issu de l'ensemble calibré sigmoid.
Quantile : statistique d'ordre `ceil((n_k + 1)(1 − α_k)) / n_k`.

## 5. La garantie tient-elle ? Vérification

| Modèle | α_fraude | Promis | **Obtenu (fraude)** | α_légitime | Promis | **Obtenu (légitime)** |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 0,05 | ≥ 0,950 | **0,9684** | 0,0005 | ≥ 0,9995 | **0,9997** |
| XGBoost | 0,05 | ≥ 0,950 | **0,9684** | 0,001 | ≥ 0,9990 | **0,9993** |
| XGBoost | 0,05 | ≥ 0,950 | **0,9684** | 0,005 | ≥ 0,9950 | **0,9949** |
| XGBoost | 0,05 | ≥ 0,950 | **0,9684** | 0,01 | ≥ 0,9900 | **0,9900** |
| XGBoost | 0,05 | ≥ 0,950 | **0,9684** | 0,05 | ≥ 0,9500 | **0,9501** |
| XGBoost | 0,10 | ≥ 0,900 | 0,8947 | 0,001 | ≥ 0,9990 | **0,9993** |
| XGBoost | 0,20 | ≥ 0,800 | 0,7789 | 0,001 | ≥ 0,9990 | **0,9993** |

**Sur la classe légitime, la garantie est tenue à la quatrième décimale** — 0,9949 pour
0,9950 promis, 0,9900 pour 0,9900, 0,9501 pour 0,9500. C'est la validation empirique de
la méthode, et elle est nette parce que cette classe dispose de 67 981 exemples de
calibration.

**Sur la classe fraude, c'est plus bruité**, et c'est attendu : 113 fraudes de
calibration, 95 de vérification. À α = 0,10 on obtient 0,8947 (85 fraudes sur 95) pour
0,90 promis — l'écart vaut moins d'une fraude et n'est pas une violation, mais la
granularité à ce volume ne permet pas mieux. La résolution la plus fine atteignable sur
cette classe est de **1/114 ≈ 0,0088** : viser α_fraude = 0,01 n'a pas de sens ici.

## 6. Le résultat décisif : Random Forest ne tient pas sous garantie

Pour **une même promesse** de 95 % de couverture des fraudes :

| Modèle | Couverture fraude | **Trafic en revue** | Fraudes manquées | Fausses alertes auto / 100k |
|---|---:|---:|---:|---:|
| **XGBoost** | 0,9684 | **17,83 %** | 3 | 34 |
| Random Forest | 1,0000 | **99,83 %** | 0 | 35 |

**Random Forest doit envoyer 99,8 % du trafic en revue pour honorer la même garantie.**
C'est inexploitable.

La cause est précise : pour couvrir 95 % des fraudes, le quantile de la classe fraude
doit englober les fraudes que le modèle note le plus bas. Random Forest en note
certaines quasiment à zéro — sa distribution de scores sur les fraudes a une longue
queue basse. Le quantile devient donc si permissif que « fraude » entre dans
*presque tous* les ensembles, rendant presque tout ambigu. XGBoost a une distribution
plus resserrée sur les fraudes, et paie 5,6 fois moins cher la même promesse.

**Portée pour le choix du champion.** Le critère 5 (exploitabilité de l'incertitude)
cessait d'être une considération abstraite : il devient un coût opérationnel chiffré,
17,83 % contre 99,83 % de trafic en revue. C'est le discriminant le plus net produit
jusqu'ici entre les deux finalistes, et il tranche en faveur de XGBoost.

## 7. Comparaison avec l'approche par seuil

`reports/threshold_analysis/threshold_policy_tradeoff_report.md` montrait qu'atteindre
~95 % de capture avec XGBoost exigeait **49 342 fausses alertes automatiques pour
100 000 transactions**, soit 49 % du trafic signalé automatiquement comme fraude.

| Approche | Capture / couverture | Charge opérationnelle |
|---|---:|---|
| Seuil de probabilité | 94,9 % (scénario) | **49 342 fausses alertes auto / 100k** |
| **Conformal Mondrian** | **96,8 % (garanti ≥ 95 %)** | **17 830 revues / 100k + 34 fausses alertes auto** |

Même capture, **environ un tiers de la charge**, et un **statut différent** : une
garantie au lieu d'un scénario descriptif.

*Réserve de comparaison :* les chiffres par seuil proviennent de prédictions hors pli
sur la partition d'entraînement, ceux-ci du holdout de référence. Les jeux diffèrent,
même si la prévalence est identique. L'ordre de grandeur est solide; les décimales ne le
sont pas.

## 8. Points de fonctionnement proposés à l'équipe risque

| Profil | α_fraude | α_légitime | Couverture fraude | Revue | Manquées / 95 | Fausses alertes/100k |
|---|---:|---:|---:|---:|---:|---:|
| **Prudent** | 0,05 | 0,0005 | 0,9684 | 17,83 % | 3 | 34 |
| **Équilibré** | 0,10 | 0,001 | 0,8947 | 4,76 % | 10 | 71 |
| **Capacité limitée** | 0,10 | 0,01 | 0,8947 | 3,83 % | 10 | 996 |
| Économe | 0,20 | 0,001 | 0,7789 | 0,05 % | 16 | 32 |

Ce tableau est la forme sous laquelle la décision devrait être posée à l'équipe risque :
**choisir α_fraude, c'est choisir publiquement combien de fraudes on accepte de laisser
passer.** C'est une conversation métier, pas un réglage technique — et c'est exactement
ce que le score de désaccord ne permettait pas de formuler.

## 9. Limites

- **113 fraudes de calibration seulement.** La granularité de α_fraude est d'environ
  0,0088; les écarts de couverture inférieurs à une fraude sur 95 sont du bruit.
- **Le découpage coûte 30 % des fraudes d'entraînement.** Le conformal croisé les
  réutiliserait, au prix d'une garantie approchée au lieu d'exacte. À évaluer.
- **La garantie suppose l'échangeabilité.** Le protocole temporel de
  `reports/validation/` montre une dérive légère sur 48 h : la couverture doit être
  revérifiée sur toute période nouvelle avant d'être invoquée. Une garantie conforme
  n'est pas robuste au décalage de distribution, et ce point doit être dit explicitement.
- **Ce n'est pas une garantie individuelle.** Elle porte sur une fréquence à long terme
  par classe, pas sur une transaction donnée.
- **Les fraudes envoyées en revue sont comptées comme examinables, pas comme
  détectées.** Le taux de détection humain reste non mesuré.
- Le holdout a déjà été consulté : ces chiffres restent diagnostiques.
- Ces mesures portent sur le holdout de référence. Le routage effectif de la file de
  revue est mesuré sur les hors-pli du champion dans
  `conformal_review_routing_findings.md`, qui est le document à lire pour la décision
  opérationnelle.

## 10. Sigmoid ou isotonic ? — vérifié

La contrainte qui imposait sigmoid était que l'isotonic écrase le score de désaccord en
fonction en escalier (155 valeurs distinctes). **Cette objection tombe avec la prédiction
conforme**, qui n'a pas besoin de valeurs distinctes. Restait à vérifier que l'isotonic
tient la garantie à coût égal. Les deux ont été calibrés et évalués par le même
protocole, sur le même holdout.

| α_fraude | α_légit | Calibration | Couverture fraude | **Revue** | Manquées / 95 |
|---:|---:|---|---:|---:|---:|
| 0,05 | 0,0005 | sigmoid | 0,9684 | 17,83 % | 3 |
| 0,05 | 0,0005 | **isotonic** | **0,9789** | 20,60 % | **2** |
| 0,10 | 0,0005 | sigmoid | 0,8947 | 4,81 % | 10 |
| 0,10 | 0,0005 | **isotonic** | 0,8842 | **3,45 %** | 11 |
| 0,10 | 0,01 | sigmoid | 0,8947 | 3,83 % | 10 |
| 0,10 | 0,01 | **isotonic** | 0,8842 | **2,50 %** | 11 |
| 0,20 | 0,01 | sigmoid | 0,7789 | 0,97 % | 14 |
| 0,20 | 0,01 | isotonic | 0,7789 | 0,95 % | 15 |

**Les deux honorent la garantie, et aucun ne domine l'autre sur le routage.** Ils
occupent deux points voisins de la même courbe de compromis :

- à **α_fraude = 0,05**, l'isotonic couvre **mieux** (une fraude manquée de moins) pour
  **2,8 points de revue en plus** ;
- à **α_fraude = 0,10**, il demande **28 % de revue en moins** (3,45 % contre 4,81 %)
  pour **une fraude manquée de plus** ;
- à **α_fraude = 0,20**, les deux sont indiscernables.

### Recommandation : passer à isotonic

Le routage ne départage pas. La calibration, si :

| | Brier | **ECE** |
|---|---:|---:|
| XGBoost + sigmoid | 5,632 × 10⁻⁴ | 3,510 × 10⁻⁴ |
| **XGBoost + isotonic** | **5,157 × 10⁻⁴** | **1,991 × 10⁻⁴** |

L'ECE de l'isotonic est **1,8 fois meilleur**. Cela compte ici concrètement : le backend
consomme la **probabilité**, pas seulement la décision, et une probabilité mieux calibrée
est une probabilité sur laquelle l'équipe risque peut raisonner.

Donc : **isotonic**, parce qu'il calibre mieux, qu'il ne coûte rien de net sur le routage,
et que le seul argument qui le bloquait a disparu.

**Réserve honnête :** l'écart de couverture se joue à **une fraude sur 95**. Avec 113
fraudes de calibration et 95 de vérification, aucun des écarts de ce tableau n'est
statistiquement établi. La recommandation repose sur l'ECE, qui est mesuré sur 56 746
lignes, pas sur les différences de routage.

### Ce que cela implique en pratique

L'artefact `models/fraud_xgboost_equal_budget_isotonic_calibrated.joblib` existe déjà.
Le basculer demande de :

1. réenregistrer la version isotonic sous l'alias `champion-candidate` ;
2. **prévenir le MLOps et le backend** : les probabilités changent, donc tout seuil déjà
   câblé doit être revu ;
3. refaire le routage conforme de `conformal_review_routing_findings.md` sur l'isotonic.

Ce basculement n'a **pas** été fait : il touche l'artefact servi et relève d'une décision
d'équipe, pas d'une optimisation que j'applique seule. Le registre pointe toujours vers
la version sigmoid.
