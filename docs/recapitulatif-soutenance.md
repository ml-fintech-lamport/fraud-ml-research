# Récapitulatif pour la soutenance — rôle Ingénieur ML

Synthèse de tout le travail du périmètre ML (tâches 2 à 7), avec les chiffres exacts et
leur source. Chaque affirmation renvoie au fichier qui la porte, pour pouvoir l'ouvrir
devant le jury.

---

## 1. Périmètre

| Tâche | Sujet | État |
|---|---|---|
| 2 | Classification et benchmark empirique | fait |
| 3 | Validation statistique | fait |
| 4 | Calibration des probabilités | fait |
| 5 | Quantification de l'incertitude | fait |
| 6 | Service FastAPI d'inférence | fait (intégration = backend) |
| 7 | Réduction de dimension et visualisation | fait |

Hors périmètre, assumé : hébergement et Kubernetes (DevOps), intégration applicative
(backend), déploiement du modèle approuvé (MLOps).

---

## 2. Les données

Jeu de fraude par carte bancaire (ULB), `datasets/creditcard.csv`.

- 284 807 lignes → **283 726** après `drop_duplicates()`
- **473 fraudes**, soit **0,167 %** — un déséquilibre de 1 pour 600
- Variables retenues : **V1 à V28 + Amount**, soit 29. `Time` est exclu.

**Pourquoi exclure `Time` ?** C'est le nombre de secondes depuis la première transaction
du jeu. Un modèle qui l'utilise apprend la position dans *ce* fichier, pas une propriété
d'une transaction. En production la valeur n'aurait aucun sens.

**Attention, point que le jury peut soulever :** V1 à V28 sont déjà les composantes
principales d'une ACP appliquée par les auteurs du jeu pour anonymiser les variables
d'origine. Toute ACP que je refais est donc une **ACP d'une ACP**. Je le dis dans le
rapport de visualisation plutôt que de le laisser découvrir.

---

## 3. Tâche 2 — Benchmark de cinq modèles

Protocole partagé : `RepeatedStratifiedKFold(5 plis × 3 répétitions, random_state=42)`.
Les cinq modèles voient **exactement les mêmes plis**, sinon la comparaison ne veut rien
dire.

| Modèle | PR-AUC (AP) | ROC-AUC | Précision @0,5 | Rappel @0,5 |
|---|---:|---:|---:|---:|
| **Random Forest** | **0,8210** | 0,9488 | 0,884 | 0,763 |
| **XGBoost** | 0,8144 | **0,9808** | 0,517 | 0,862 |
| Régression logistique | 0,7424 | 0,9821 | 0,059 | 0,910 |
| LinearSVC | 0,7399 | 0,9820 | 0,071 | 0,903 |
| MLP | 0,7384 | 0,9725 | 0,096 | 0,887 |

Source : `reports/model_selection/five_model_benchmark_shortlist.csv`

**Pourquoi la PR-AUC et pas l'exactitude.** À 0,167 % de fraudes, un modèle qui répond
« jamais de fraude » obtient 99,83 % d'exactitude. L'exactitude est inutilisable ici. La
PR-AUC ne regarde que la classe rare.

**Pourquoi la ROC-AUC trompe aussi.** La régression logistique a la **meilleure** ROC-AUC
(0,9821) et une précision de **5,9 %** : sur 100 alertes, 94 sont fausses. La ROC-AUC est
optimiste en cas de forte asymétrie, parce que son dénominateur est le grand nombre de
vrais négatifs. C'est la raison pour laquelle PR-AUC est la métrique de décision.

**Pourquoi LinearSVC et pas un SVM à noyau.** Un SVM à noyau RBF est en O(n²) à
l'entraînement ; sur 283 726 lignes × 15 plis, ce n'était pas tenable dans le budget de
calcul partagé. LinearSVC donne la même famille de frontière linéaire que la régression
logistique, et les deux obtiennent effectivement des résultats indiscernables
(0,7399 contre 0,7424, p = 0,84). C'est un choix de budget, pas un oubli, et il faut le
dire ainsi.

---

## 4. Tâche 3 — Validation statistique

### Friedman (les modèles diffèrent-ils du tout ?)

Sur les 7 métriques, le test rejette l'hypothèse nulle après correction de Holm :

| Métrique | χ² | p corrigé (Holm) | W de Kendall |
|---|---:|---:|---:|
| PR-AUC | 45,49 | 6,3 × 10⁻⁹ | 0,758 |
| MCC | 55,84 | 8,7 × 10⁻¹¹ | 0,931 |
| F1 | 57,17 | 8,0 × 10⁻¹¹ | 0,953 |
| ROC-AUC | 36,48 | 2,3 × 10⁻⁷ | 0,608 |

Source : `reports/statistics/benchmark_friedman_results.csv`

Le W de Kendall est la **taille d'effet** : 0,95 signifie que le classement des modèles
est quasiment identique d'un pli à l'autre. Ce n'est pas du bruit.

### Comparaisons par paires — correction de Nadeau–Bengio

**Le point méthodologique le plus important à défendre.** Un test t apparié ordinaire sur
de la validation croisée répétée est **invalide** : les plis partagent des données
d'entraînement, donc les différences ne sont pas indépendantes. La variance est
sous-estimée et on déclare significatif ce qui ne l'est pas.

La correction de Nadeau–Bengio gonfle l'erreur standard pour tenir compte du
recouvrement entre ensembles d'entraînement. Exemple lisible dans
`reports/statistics/benchmark_pairwise_tests.csv` :

- LinearSVC vs Random Forest : écart −0,0811, **t corrigé = −4,65**, p = 0,00037,
  **d de Cohen = −2,62** → écart réel et massif.
- LinearSVC vs régression logistique : écart −0,0025, t = −0,21, p = 0,839,
  Holm = 1,000 → **aucune différence**.

J'applique ensuite Holm sur la famille des 10 comparaisons par métrique, et des
intervalles de confiance à 95 % avec correction de Bonferroni.

**Si le jury demande pourquoi Holm et pas Bonferroni :** Holm est uniformément plus
puissant que Bonferroni tout en contrôlant le même risque d'erreur de famille. Il n'y a
pas de raison de préférer Bonferroni pour les tests ; je le garde seulement pour les
intervalles, où la version séquentielle n'est pas standard.

---

## 5. La question centrale : le modèle prédit-il, ou mémorise-t-il ?

Avec 473 fraudes sur 283 726 lignes, c'est la question que tout jury posera. J'y ai
répondu par **trois protocoles indépendants**, pas par une intuition.

| Protocole | Random Forest | XGBoost | Lecture |
|---|---:|---:|---|
| A — VC aléatoire | 0,8227 | 0,8140 | référence |
| D — VC par **groupes** de fraudes | **0,8276** | 0,8055 | pas de chute |
| C — **temporel**, fenêtre étendue | 0,7817 | 0,7920 | léger recul |
| E — **étiquettes permutées** | **0,0015** | **0,0017** | effondrement |

Source : `reports/validation/generalization_protocol_summary.csv`

**Comment lire ces quatre lignes :**

1. **Protocole D.** Les fraudes arrivent par rafales (même carte, même fraudeur, à
   quelques minutes d'intervalle). Une VC aléatoire peut mettre deux fraudes de la même
   rafale de part et d'autre du découpage : le modèle « reconnaît » alors sa jumelle au
   lieu de généraliser. J'ai donc regroupé les fraudes en composantes connexes par
   proximité et appliqué `StratifiedGroupKFold`, pour qu'une rafale entière reste du même
   côté. Le score **ne baisse pas** (0,8276 contre 0,8227). Donc ce n'était pas de la
   mémorisation de rafales.

2. **Protocole E, le contrôle négatif.** Je permute les étiquettes au hasard : il n'y a
   plus rien à apprendre. Le score tombe à **0,0015**, soit exactement le taux de base
   (0,167 %). Si le pipeline avait une fuite, il aurait trouvé un signal même ici.
   **C'est la preuve que le protocole lui-même est sain.**

3. **Protocole C.** Recul modéré en temporel (0,78), attendu : les schémas de fraude
   dérivent dans le temps. Cela plaide pour du réentraînement périodique, pas contre le
   modèle.

### La preuve la plus parlante : la pureté du voisinage

Pour chaque fraude, je mesure la part de fraudes parmi ses **20 plus proches voisins**,
mesurée sur les 283 726 lignes complètes :

| Catégorie | Part de voisins fraudeurs | Rapport au taux de base |
|---|---:|---:|
| Fraudes **détectées** | **83,9 %** | × 502 |
| Fraudes **manquées** | 5,6 % | × 34 |
| Fausses alertes | 53,3 % | × 319 |

Et surtout : **47 fraudes manquées sur 69 (68 %) n'ont aucun voisin fraudeur**, contre
**2 sur 309 (0,6 %)** parmi les détectées. Mann-Whitney U = 21 003, p = 1,6 × 10⁻³⁷.

**Conclusion défendable :** le modèle apprend une **région** de l'espace où les fraudes se
concentrent. Il réussit quand une fraude tombe dans cette région, et échoue quand elle est
isolée. Ce n'est pas de la mémorisation ligne à ligne — c'est de la généralisation
structurelle, avec une limite nette et identifiée.

---

## 6. Le déséquilibre des classes — et la démonstration de la fuite

### Ce que fait le pipeline

| # | Mécanisme | Rôle |
|---|---|---|
| 1 | `scale_pos_weight = 599,48` dans XGBoost | **traite** le déséquilibre, dans la perte |
| 2 | calibration sigmoïde à 3 plis par-dessus | **répare** la distorsion de probabilité que la pondération provoque |
| 3 | stratification du découpage et des plis | conserve les 0,167 % dans chaque pli |
| 4 | PR-AUC primaire, plus MCC et Brier | **rend le déséquilibre visible** |

**Les données ne sont jamais modifiées.** Le déséquilibre est traité dans la fonction de
perte, pas dans l'échantillon. Preuve que la calibration fait son travail : sur la
partition de diagnostic, la probabilité moyenne prédite vaut **0,00154** pour une
prévalence réelle de **0,00167**, soit une inflation de **×0,92**.

Fiche de décision complète, avec les raisons de conserver la pondération malgré la mesure
qui suggère de la retirer : `reports/model_selection/imbalance_handling_decision.md`.

### Ce qui a été testé et écarté

Huit stratégies — six familles — testées, **appliquées à l'intérieur de chaque pli
d'entraînement**, après un `StandardScaler` local au pli : aucune, `class_weight`,
`RandomUnderSampler` (1:10 et 1:1), SMOTE (1:10 et 1:1), SMOTEENN, SMOTETomek.

| Stratégie | PR-AUC (meilleur modèle) |
|---|---:|
| `LEAKY_smote_before_split` *(démonstration)* | **1,0000** |
| aucune (XGBoost) | 0,8452 |
| `smotetomek` / `smote_0.10` (RF) | 0,8449 |

Source : `reports/benchmarks/imbalance_strategies/`

### Le résultat à montrer au jury

J'ai construit volontairement un artefact **fuité** : SMOTE appliqué *avant* le découpage.
Il obtient une **PR-AUC de 1,0000** — un score parfait.

C'est la démonstration la plus claire du principe : SMOTE crée des fraudes synthétiques
par interpolation entre fraudes voisines. Si on l'applique avant le découpage, une fraude
synthétique dérivée d'une fraude de validation se retrouve dans l'entraînement. Le modèle
a alors littéralement vu une copie interpolée de ce qu'on lui demande de prédire. Le 1,000
n'est pas une performance, c'est un thermomètre cassé.

**Et le résultat honnête :** une fois le rééchantillonnage correctement placé dans le pli,
**il n'apporte rien**. XGBoost sans aucun rééchantillonnage (0,8452) fait aussi bien que
les meilleures stratégies. C'est un résultat négatif, et je le présente comme tel : la
bonne réponse au déséquilibre ici n'est pas de rééchantillonner, c'est de **choisir la
bonne métrique** et de **calibrer les probabilités**.

---

## 7. Tâche 4 — Calibration

Un modèle peut bien classer et mal estimer. Le backend consomme la **probabilité**, donc
sa justesse compte autant que l'ordre.

`CalibratedClassifierCV`, sigmoïde contre isotonique, ensemble à 3 plis. ECE mesurée sur
des bins d'événements rares fixés.

| Candidat | PR-AUC | Brier | **ECE** |
|---|---:|---:|---:|
| XGBoost + sigmoïde | 0,7913 | 5,63 × 10⁻⁴ | 3,51 × 10⁻⁴ |
| **XGBoost + isotonique** | 0,7959 | **5,16 × 10⁻⁴** | **1,99 × 10⁻⁴** |
| RF + sigmoïde | 0,8071 | 5,27 × 10⁻⁴ | 2,19 × 10⁻⁴ |

Source : `reports/calibration/equal_budget_calibration_comparison.csv`

L'isotonique calibre **1,8 fois mieux** que la sigmoïde pour XGBoost. L'artefact
actuellement enregistré est la version **sigmoïde** ; la recommandation documentée est de
passer à l'isotonique, mais cela change les probabilités servies et donc tout seuil déjà
câblé côté backend : c'est une décision d'équipe, pas une optimisation unilatérale.

---

## 8. Tâche 5 — Incertitude : prédiction conforme

### Pourquoi pas simplement un seuil

Un seuil ne promet rien. La **prédiction conforme** donne une garantie de couverture
valable à échantillon fini, sans hypothèse sur la distribution — seulement
l'échangeabilité.

### Conforme split de Mondrian (conditionnel à la classe)

Score de non-conformité : `s(x,k) = 1 − p_k(x)`. Quantile au rang
`⌈(n_k+1)(1−α_k)⌉`, et **`+inf` si le rang est inatteignable** — on ne promet pas une
couverture que l'échantillon de calibration ne peut pas soutenir.

Quatre sorties : `{0}` approuver, `{1}` agir, `{0,1}` ambigu → revue, `{}` aberrant → revue.

**Pourquoi « de Mondrian », c'est-à-dire un α par classe.** Ma première version imposait
le même taux d'erreur aux deux classes : elle envoyait 94,9 % du trafic en revue à
α = 0,20. C'était un défaut de conception, pas un résultat. Avec un α séparé :
α_fraude = la promesse métier, α_légitime = le volume de revue accepté.

### Le résultat qui a désigné le champion

Pour garantir **95 % de couverture de la classe fraude** :

| Modèle | Trafic envoyé en revue |
|---|---:|
| **XGBoost** | **17,83 %** |
| Random Forest | **99,83 %** |

La garantie de couverture de la classe légitime est tenue à la quatrième décimale
(0,9949 / 0,9950 ; 0,9900 / 0,9900 ; 0,9501 / 0,9500).

### Routage de la revue, à capacité et capture égales

Sur les prédictions hors pli du champion, la règle conforme est comparée à un seuil à qui
l'on donne **la même capacité de revue et la même capture de fraude** :

| α_fraude | α_légit | Revue | Capture | FP conforme /100k | FP seuil /100k | Gain |
|---:|---:|---:|---:|---:|---:|---:|
| 0,20 | 0,01 | 0,98 % | 89,1 % | 23 | 374 | 16,1× |
| 0,20 | 0,02 | 2,00 % | 90,1 % | 23 | 209 | 9,0× |
| 0,20 | 0,05 | 5,01 % | 92,2 % | 23 | 1 151 | 49,6× |
| 0,05 | 0,0005 | 34,3 % | 94,7 % | 52 | 2 147 | 41,1× |

Source : `reports/uncertainty/conformal_review_routing_findings.md`

La famille α_fraude = 0,20 maintient les fausses alertes **constantes à 23/100k** pendant
que la capture passe de 84,7 % à 92,2 %.

**À dire avant qu'on ne le trouve :** le conforme **ne gagne pas partout**. Autour de
α_fraude = 0,10 avec un α_légitime intermédiaire, il fait 0,48× à 0,87× — moins bien. Le
rapport le dit.

---

## 9. Le champion : XGBoost — et pourquoi, alors qu'il n'a pas la meilleure PR-AUC

C'est **la** question de soutenance. Random Forest a une meilleure PR-AUC (0,8210 contre
0,8144). Quatre raisons de ne pas le retenir :

1. **L'incertitude de Random Forest est inexploitable.** À pleine précision flottante,
   **98,2 % de ses scores d'incertitude sont ex æquo**. Il remplit donc **63 %** d'une
   file de revue à 5 % de capacité et **82 %** d'une file à 10 % de façon **arbitraire**.
   On ne peut pas construire une file de revue sur un classement qui n'existe pas.
2. **Le résultat conforme :** 99,83 % du trafic en revue contre 17,83 %. Décisif.
3. **La latence :** médiane **60,9 ms** contre 313,9 ms tel quel (119,6 ms mono-thread) ;
   artefact 0,67 Mo contre 4,88 Mo.
4. **Le ROC-AUC :** 0,9808 contre 0,9488 — XGBoost ordonne mieux sur toute la plage.

L'écart de PR-AUC de 0,0066 n'est pas statistiquement établi ; les écarts d'incertitude et
de latence, eux, le sont.

Source : `reports/model_selection/champion_decision.md`

---

## 10. Tâche 6 — Service d'inférence

FastAPI : `/predict`, `/health`, `/ready`, `/metrics`. Configuration par variables
d'environnement (`ML_MODEL_PATH`, `ML_INFERENCE_THREADS`, `ML_PREDICTION_THRESHOLD`,
`ML_MODEL_VERSION`).

**Le point de conception à défendre :** une violation de contrat renvoie **422, jamais
5xx**. Un 5xx dit à l'appelant que le serveur est fautif, donc la logique de réessai et le
disjoncteur de Spring rejoueraient une requête qui ne peut **jamais** aboutir. Un bug réel
existait sur ce point (`RequestValidationError.errors()` contient l'objet exception, dont
la sérialisation échouait en 500) : corrigé et verrouillé par un test.

Validation : les 200 charges utiles d'exemple passées au service réel avec le champion →
**200/200 en HTTP 200**, toutes conformes au contrat, **médiane 60,9 ms, p95 66,8 ms**.

L'intégration applicative est au backend, par accord d'équipe. Le contrat est dans
`reports/handoffs/backend_inference_contract.md`.

---

## 11. Tâche 7 — Réduction de dimension

PCA, t-SNE (perplexité 30, `init="pca"`), UMAP (`n_neighbors=15`, `min_dist=0.1`) sur les
29 variables standardisées. Échantillon : 378 fraudes + 20 000 légitimes.

- **L'ACP n'explique que 22,9 %** de la variance (CP1 16,9 %, CP2 5,9 %). Attendu : les
  variables *sont déjà* des composantes principales, donc leur variance est par
  construction étalée.
- Les points sont colorés par **résultat hors pli** (19 988 VN / 309 détectées /
  69 manquées / 12 fausses alertes), ce qui rend la figure explicative et non décorative :
  on voit les fraudes manquées là où la pureté du voisinage le prédit.

Source : `reports/visualization/dimensionality_reduction_findings.md`

---

## 12. MLflow et traçabilité

- Expérience `FinTech-Fraud-Classification`, **24 runs actifs, 0 doublon**.
- Registre : champion en **version 2**, alias `champion-candidate` ; Random Forest en
  `challenger`. La v1 datait de novembre et ne portait aucune métrique.
- Les 9 scripts lisent `MLFLOW_TRACKING_URI`, testé dans les deux sens.
- Procédure de bascule : `reports/handoffs/mlflow_migration_runbook.md`.

**Incident résolu, bon à raconter :** l'expérience avait été créée quand le dossier
s'appelait `FinTech-ML`. MLflow fige `artifact_location` à la création, donc les 23 runs
pointaient vers un chemin obsolète, et le dossier local contenait une copie figée de
67 Mo **sans le champion**. Réparation : sauvegarde, puis réécriture de **54 lignes** de
chemins dans quatre tables, plus 4 fichiers `MLmodel`. Vérification : 24/24 runs
résolvent, champion et challenger rechargés depuis leurs alias avec un **écart maximal de
0,0**.

---

## 13. Tests

**26 tests**, en deux suites.

- `tests/test_service_contract.py` (9) — le contrat du service, surtout le 422.
- `tests/test_ml_methods.py` (17) — les **affirmations dont dépendent les rapports** : la
  garantie conforme tient sur données échangeables ; le quantile renvoie `+inf` quand
  l'échantillon est trop petit ; la comptabilité du routage ne perd ni ne double-compte
  une fraude ; Holm est monotone et jamais optimiste ; chaque stratégie de
  rééchantillonnage fait ce que son nom promet ; une figure ne masque pas ses propres
  points.

**Vérifiés par mutation** — un test qui passe toujours ne vaut rien. Casser le `+1` de la
correction à échantillon fini, ou laisser une décision automatique primer sur la revue,
les fait échouer.

---

## 14. Les erreurs trouvées et corrigées — à assumer, pas à cacher

Un jury accueille mieux un dossier qui signale ses propres fautes qu'un dossier lisse.

1. **Le « 93,2 % d'ex æquo » était faux.** Le chiffre venait d'un `np.round(…, 8)` non
   documenté dans la fonction de mesure. À pleine précision sur les prédictions du
   champion : **3,2 %**, et **0 %** de file arbitraire. J'ai corrigé la métrique et quatre
   documents. *Ce qui survit correctement :* l'écart relatif médian entre valeurs
   distinctes consécutives est de **5,5 × 10⁻⁷** — l'ordre existe mais ne porte pas
   d'information. Et Random Forest, lui, est **réellement** à 98,2 % d'ex æquo.
2. **Les scénarios de seuil étaient calculés sur le mauvais modèle** (configurations de
   novembre, pas le champion). Trois rapports portent désormais un bandeau « périmé », le
   métadonnée un drapeau lisible par machine, et le script générateur un avertissement.
3. **Ma première prédiction conforme était mal conçue** (un seul α pour les deux classes).
4. **Mon propre test était fautif**, pas le service : `TestClient(app)` sans bloc `with`
   ne déclenche pas le cycle de vie, donc le modèle n'était pas chargé.

---

## 15. Ce qui n'est pas fait, et pourquoi

| Point | Raison |
|---|---|
| Bascule vers MLflow partagé | attend `MLFLOW_TRACKING_URI` du DevOps |
| Passage à l'isotonique | décision d'équipe : change les probabilités servies |
| SLO de latence | à re-mesurer dans Kubernetes, pas sur ma machine |
| Évaluation finale indépendante | protocole écrit, exécution réservée à l'évaluation finale ; portée de la limite dans `reports/evaluation/independent_evaluation_limitation.md` |
| Seuil métier approuvé | relève du métier, pas du ML |

---

## 16. Questions probables du jury — réponses courtes

**« Pourquoi pas l'exactitude ? »** 99,83 % en répondant toujours « légitime ».

**« Votre modèle mémorise-t-il ? »** Trois protocoles disent non : VC par groupes sans
chute, étiquettes permutées effondrées au taux de base, et pureté du voisinage × 502 sur
les fraudes détectées contre × 34 sur les manquées.

**« Pourquoi XGBoost alors que RF a une meilleure PR-AUC ? »** Parce que l'écart de PR-AUC
(0,0066) n'est pas établi, et que l'incertitude de RF est à 98,2 % ex æquo : il faudrait
envoyer 99,8 % du trafic en revue pour garantir 95 % de couverture, contre 17,8 %.

**« Qu'avez-vous fait contre le déséquilibre ? »** Pondération de classe
(`scale_pos_weight = 599,48`) dans la perte, puis calibration sigmoïde par-dessus, plis
stratifiés, et PR-AUC comme métrique primaire. Les données ne sont jamais modifiées.

**« Le rééchantillonnage vous a-t-il aidée ? »** Non, et c'est un résultat. Correctement
placé dans le pli, il n'apporte rien. Mal placé, il donne une PR-AUC de 1,000 — je l'ai
démontré exprès.

**« Votre pondération est-elle du cost-sensitive learning ? »** Par le mécanisme oui, par
l'intention non : 599,48 est le ratio de fréquence des classes, pas un coût arbitré par le
métier. Il équivaut à poser le seuil au taux de base.

**« Pourquoi un test t corrigé ? »** Les plis partagent des données d'entraînement, donc
les différences ne sont pas indépendantes ; un t ordinaire sous-estime la variance et
déclare significatif ce qui ne l'est pas.

**« Qu'est-ce que la prédiction conforme garantit exactement ? »** Un taux de couverture
valable à échantillon fini, sous la seule hypothèse d'échangeabilité. Pas que le modèle
est bon : que la **promesse de couverture** est tenue — vérifiée ici à la quatrième
décimale sur la classe légitime.

**« Pourquoi la classe fraude est-elle plus bruitée ? »** 113 fraudes de calibration
seulement, donc le taux d'erreur le plus fin atteignable est ≈ 0,0088. La garantie est
honnête, pas la précision du réglage.

**« Y a-t-il des limites ? »** Oui, trois : le recul temporel (0,78) impose du
réentraînement ; les fraudes isolées restent manquées par construction ; et aucun seuil
métier n'est approuvé, donc rien de ceci n'est une politique de production.
