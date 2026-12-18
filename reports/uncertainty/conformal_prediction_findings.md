# Prédiction conforme — quantification de l'incertitude avec garantie

**Ce que cela remplace.** Le score de désaccord d'ensemble laisse **93,2 % des lignes à
égalité** avec au moins une autre. Trier une file de revue humaine par ce score revient
à trier au hasard, et sa valeur (5 × 10⁻⁵) n'a aucune unité interprétable — c'est
pourquoi aucun seuil de revue n'a jamais pu être négocié avec l'équipe risque.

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

## 10. Conséquence pour la calibration

Une fois le score de désaccord remplacé, la contrainte qui imposait sigmoid disparaît :
isotonic détruisait la résolution de l'incertitude (155 valeurs distinctes), mais la
prédiction conforme n'a pas besoin de valeurs distinctes — seulement d'un ordre. Or
isotonic donne un meilleur ECE (1,99 × 10⁻⁴ contre 3,51 × 10⁻⁴ pour XGBoost).

**Prochaine vérification :** rejouer ce protocole conforme sur l'artefact isotonic. S'il
tient la même garantie à charge de revue égale ou moindre, isotonic devient le choix de
calibration du champion.
