# Décision du champion — règle de départage et conclusion

**Champion déclaré : XGBoost calibré.**
**Challenger conservé : Random Forest calibré.**

Statut : décision d'ingénierie documentée, prise sur données de validation. Elle n'est
pas une affirmation de supériorité statistique, et elle reste subordonnée à
l'évaluation finale indépendante décrite dans
`reports/evaluation/final_independent_evaluation_protocol.md`.

---

## 1. Pourquoi une règle était nécessaire

Le benchmark à cinq modèles ne départage pas Random Forest et XGBoost sur la métrique
primaire. Différence de PR-AUC moyenne : **+0,0067 en faveur de RF**, p de Holm = 1,00,
IC simultané Bonferroni [−0,0209 ; +0,0342], qui contient zéro. Les deux modèles sont
**statistiquement indiscernables** sur ce critère.

Le cahier des charges demande deux choses qui semblent s'opposer :

- tâche 3 : « déterminer si les différences de performance sont statistiquement
  significatives » ;
- tâches 5 et 6 : déployer **le modèle sélectionné**.

Il n'y a pas de contradiction. La tâche 3 demande de *tester* la significativité, pas
d'exiger qu'un gagnant soit significatif. Quand la métrique primaire conclut à
l'égalité, la réponse correcte n'est ni de choisir au hasard, ni de refuser de choisir :
c'est de **déclarer une règle de départage et de l'appliquer**.

Ne pas déclarer de champion était la bonne posture tant que les critères de départage
n'étaient pas mesurés. Deux d'entre eux — la latence d'inférence et la robustesse à un
décalage temporel — ne l'étaient pas. Ils le sont désormais.

---

## 2. La règle

Appliquée dans cet ordre, en s'arrêtant au premier critère qui tranche :

| Rang | Critère | Justification |
|---|---|---|
| 1 | PR-AUC, test apparié corrigé pour CV répétée, correction de Holm | Métrique primaire : la fraude est très minoritaire |
| 2 | Robustesse au décalage temporel (protocole C) | Le service score des transactions futures, pas des transactions mélangées |
| 3 | Qualité de calibration après calibration (Brier, ECE) | Toute l'architecture route sur la probabilité ; une probabilité fausse corrompt la décision métier |
| 4 | Rappel au point de fonctionnement, à précision acceptable | L'objectif exprimé est de manquer le moins de fraudes possible |
| 5 | Exploitabilité du score d'incertitude | La file de revue humaine est triée par ce score ; chez RF les ex æquo massifs la rendent arbitraire, et chez le champion l'ordre existe mais ne porte pas d'information |
| 6 | Latence d'inférence par requête et taille d'empreinte | Exigence explicite de la tâche 2 ; contraint les tâches 8, 9 et 10 |
| 7 | Parcimonie et coût d'exploitation | Départage les égalités résiduelles |

**Honnêteté sur la règle.** Cette hiérarchie a été écrite *après* avoir observé les
résultats, pas pré-enregistrée avant. Ce n'est donc pas une procédure inférentielle :
c'est une convention de décision explicite et auditable. La conséquence est précise et
doit être reprise telle quelle dans le rapport : la conclusion défendable est
**« XGBoost est au moins équivalent sur la métrique primaire et meilleur sur tous les
critères secondaires »**, et non « XGBoost est significativement meilleur ». Pour une
sélection pré-enregistrée, il faudrait figer cette règle puis la vérifier sur un jeu
indépendant neuf.

---

## 3. Application de la règle

### Critère 1 — PR-AUC : égalité, mais RF nominalement devant partout

| Protocole | Random Forest | XGBoost | Écart |
|---|---:|---:|---:|
| Benchmark 5×3, configurations initiales | **0,8210** | 0,8144 | +0,0067 |
| CV aléatoire 5 plis (revérification) | **0,8227** | 0,8140 | +0,0087 |
| CV par groupes, rafales isolées | **0,8276** | 0,8055 | +0,0221 |
| **Réglage à budget égal, 15 plis** | **0,8267** | 0,8121 | **+0,0147** |

Test apparié corrigé sur le réglage à budget égal : **p = 0,224**. Non concluant. Le
critère 1 ne tranche pas, et l'on passe au critère 2.

**Mais il faut le dire franchement : RF est nominalement devant dans les quatre
protocoles non temporels, sans exception.** Aucun écart n'est individuellement
significatif, et ils restent souvent sous l'écart-type entre plis — une direction
constante sur quatre protocoles indépendants constitue néanmoins une indication faible
mais réelle en faveur de RF sur la qualité de classement pure. Qui place la PR-AUC
au-dessus de tout et accepte une cohérence nominale comme preuve peut défendre Random
Forest. Ce document ne le fait pas, parce que la règle exige la significativité au
critère 1 ; cette lecture alternative est légitime et doit figurer au rapport.

#### Correction : l'avantage de réglage de XGBoost n'existait pas

Le dossier indiquait XGBoost réglé à 0,8309 contre Random Forest réglé à 0,8152, ce qui
suggérait un avantage net. **Cette comparaison était fausse sur deux plans :** les
budgets de recherche différaient (6 configurations contre 4) *et* les deux chiffres
provenaient chacun d'une revalidation sur **3 plis × 1 répétition** seulement.

Au même budget (12 configurations chacun), sur les mêmes 15 plis que le benchmark,
l'ordre **s'inverse** : RF 0,8267 contre XGBoost 0,8121. L'avantage apparent de
XGBoost au réglage était un artefact du budget inégal. Les anciens chiffres sont
remplacés par `reports/benchmarks/equal_budget_tuning/`.

### Critère 2 — décalage temporel : XGBoost

| Protocole | Random Forest | XGBoost |
|---|---:|---:|
| PR-AUC, CV aléatoire | 0,8227 | 0,8140 |
| PR-AUC, découpage temporel | 0,7817 | **0,7920** |
| Variation | **−0,0410** | **−0,0220** |
| Rappel @0,5, CV aléatoire | 0,763 | 0,856 |
| Rappel @0,5, découpage temporel | 0,684 | **0,816** |
| Perte de rappel | **−0,079** | **−0,040** |

L'ordre **s'inverse** dès qu'on entraîne sur le passé et qu'on score le futur. RF perd
presque deux fois plus de PR-AUC et deux fois plus de rappel que XGBoost. Comme le
service score des transactions futures, c'est le protocole le plus proche de l'usage
réel, et il favorise XGBoost.

*Réserve :* les fenêtres temporelles ne contiennent que quelques dizaines de fraudes,
d'où une variance élevée (écart-type 0,077–0,099). Ce critère est indicatif, pas
concluant à lui seul. Il est renforcé, et non contredit, par les critères suivants.

### Critère 3 — calibration : non concluant sur les configurations à budget égal

**Ce critère a changé de camp et ne départage plus.** Les anciens chiffres étaient
issus des configurations à budgets inégaux. Recalculés sur les configurations à budget
égal (`reports/calibration/equal_budget_calibration_uncertainty.json`), quatre
combinaisons modèle × méthode :

| Candidat | AP | ROC-AUC | Brier | ECE | Inflation |
|---|---:|---:|---:|---:|---:|
| RF + sigmoid | **0,8071** | 0,9492 | 5,273 × 10⁻⁴ | 2,191 × 10⁻⁴ | 0,91 |
| RF + isotonic | 0,8056 | 0,9422 | **4,896 × 10⁻⁴** | 2,292 × 10⁻⁴ | 0,90 |
| XGBoost + sigmoid | 0,7913 | **0,9736** | 5,632 × 10⁻⁴ | 3,510 × 10⁻⁴ | 0,92 |
| XGBoost + isotonic | 0,7959 | 0,9725 | 5,157 × 10⁻⁴ | **1,991 × 10⁻⁴** | 0,93 |

Le résultat est **mixte** : RF prend le meilleur Brier, XGBoost+isotonic le meilleur
ECE, et les écarts sont faibles sur un holdout unique sans intervalle de confiance.
L'ancienne affirmation « XGBoost est meilleur sur les quatre mesures, avec un ECE deux
fois moindre » **ne tient plus** et est retirée.

Les quatre candidats sont néanmoins **bien calibrés dans l'absolu** : l'inflation de
probabilité vaut 0,90 à 0,93 partout, donc aucun ne fausse le risque. Le critère 3 ne
disqualifie personne; il ne départage simplement plus.

**Effet de bord à retenir pour la tâche 4 :** isotonic améliore Brier, ECE et MCC, mais
**détruit la résolution de l'incertitude** (voir critère 5) — c'est une fonction en
escalier, qui projette de nombreuses probabilités sur une même valeur. Tant que
l'incertitude repose sur le désaccord d'ensemble, sigmoid reste obligatoire. Si la
prédiction conforme remplace ce score, isotonic redevient le meilleur choix de
calibration.

### Critère 4 — rappel au point de fonctionnement : XGBoost, sur les artefacts calibrés

Ce critère doit être lu **sur les modèles calibrés**, car ce sont eux qui se déploient.

Artefacts calibrés, partition de référence :

| Mesure @ probabilité 0,5 | Random Forest | XGBoost |
|---|---:|---:|
| Rappel | 0,663 | **0,768** |
| Précision | **0,940** | 0,849 |
| F1 | 0,778 | **0,807** |
| MCC | 0,789 | **0,807** |

XGBoost capte **10 points de rappel de plus**, au prix de 9 points de précision, et
mène sur F1 et MCC. Vu l'objectif déclaré — manquer le moins de fraudes possible —
l'arbitrage penche pour XGBoost.

**Pourquoi les chiffres du réglage à budget égal disent l'inverse.** Sur les modèles
*non calibrés* de ce réglage, RF paraît très supérieur au seuil 0,5 : MCC 0,838 contre
0,662, précision 0,897 contre 0,513. C'est un **artefact de seuil, pas une propriété du
modèle**. `scale_pos_weight` fait monter les probabilités de XGBoost, si bien que 0,5
est une coupure beaucoup trop basse pour lui : il sur-signale. La calibration sigmoid
corrige précisément cela — et une fois calibré, XGBoost repasse devant sur le MCC. Les
métriques à seuil fixe sur des probabilités non calibrées ne doivent pas servir à
départager deux modèles dont les échelles de probabilité diffèrent.

À noter que le seuil 0,5 reste descriptif ; le seuil métier doit être choisi sur les
tableaux de `reports/threshold_analysis/`.

### Critère 5 — exploitabilité de l'incertitude : XGBoost, mais la méthode est à remplacer

Sur 56 746 lignes du holdout, configurations à budget égal :

| Candidat | Valeurs distinctes | Lignes ex æquo *(arrondi 8 déc.)* | p50 = p90 ? |
|---|---:|---:|:---:|
| **XGBoost + sigmoid** | **6 343** | **93,2 %** | non |
| RF + sigmoid | 2 132 | 97,2 % | **oui** |
| XGBoost + isotonic | 1 042 | 98,9 % | non |
| RF + isotonic | **155** | **99,9 %** | **oui** |

XGBoost + sigmoid est le moins dégénéré, et nettement. Le critère 5 lui revient.

> **Correction (18 décembre).** La colonne « lignes ex æquo » ci-dessus est mesurée
> **après arrondi à 8 décimales**, ce que la version précédente de cette note ne disait
> pas. **À pleine précision, le champion n'a que 3,2 % de lignes ex æquo**, et sa file de
> revue n'est pas remplie arbitrairement. J'en avais tiré une conclusion trop forte.
>
> Ce qui subsiste, et qui est le vrai point : l'écart relatif médian entre deux valeurs
> consécutives distinctes vaut **5,5 × 10⁻⁷**. L'ordre existe mais ne porte pas
> d'information — c'est une distinction sans différence.
>
> Pour **Random Forest**, en revanche, les égalités sont massives **à pleine précision**
> (98,2 %) : à 10 % de capacité, **82 % de sa file est attribuée entre transactions que
> le score déclare exactement égales**. Cet élément-là renforce le choix du champion, et
> il tient. Mesures : `reports/uncertainty/conformal_review_routing_findings.md`.

Conséquence directe : **la file de revue humaine ne peut pas être ordonnée par ce
score.** Trier 93 % de valeurs identiques revient à trier au hasard. Ce n'est pas un
défaut d'un modèle, c'est une limite de la méthode du désaccord d'ensemble à cette
prévalence — trois modèles de pli produisent trop peu de valeurs distinctes.

C'est l'argument décisif pour la prédiction conforme (§6), qui est explicitement
autorisée par la tâche 4 du sujet.

#### Mise à jour : le critère 5 est devenu un coût opérationnel chiffré

La prédiction conforme a été implémentée
(`reports/uncertainty/conformal_prediction_findings.md`). Elle transforme ce critère,
jusqu'ici abstrait, en un nombre directement comparable. Pour **une même promesse** de
95 % de couverture des fraudes :

| Modèle | Couverture fraude | **Trafic en revue** | Fausses alertes auto / 100k |
|---|---:|---:|---:|
| **XGBoost** | 0,9684 | **17,83 %** | 34 |
| Random Forest | 1,0000 | **99,83 %** | 35 |

**Random Forest doit envoyer 99,8 % du trafic en revue pour tenir la même garantie.**
Sa distribution de scores sur les fraudes a une longue queue basse — il en note
certaines quasiment à zéro — si bien que le quantile de la classe fraude devient si
permissif que presque tout devient ambigu. XGBoost paie **5,6 fois moins cher** la même
promesse.

C'est **le discriminant le plus net produit entre les deux finalistes**, et il
compense largement l'affaiblissement du critère 3. Il porte en outre sur la grandeur qui
compte le plus pour l'exploitation : la charge de revue humaine.

### Critère 6 — latence et empreinte : XGBoost

`reports/evaluation/inference_latency.json`, une ligne par requête, incertitude
comprise :

| Mesure | Random Forest | XGBoost |
|---|---:|---:|
| Médiane, `n_jobs=1` | 88,7 ms | **59,4 ms** |
| p95, `n_jobs=1` | 125,0 ms | **64,4 ms** |
| p99, `n_jobs=1` | 166,8 ms | **86,3 ms** |
| Médiane, artefact tel que sérialisé (`n_jobs=4`) | 249,6 ms | **59,0 ms** |
| Taille d'artefact | 1,78 Mo | **0,83 Mo** |
| Temps de chargement | 2,07 s | **0,07 s** |

XGBoost est 1,5× plus rapide à la médiane et **1,9× plus rapide au p99**. La queue de
distribution importe davantage que la médiane pour une alerte de latence (tâche 10).
Le chargement 30× plus rapide compte pour la sonde `readiness` et les mises à jour
progressives (tâche 8).

### Résultat de la règle, après recalcul sur les configurations à budget égal

| Critère | Verdict |
|---|---|
| 1 — PR-AUC | **égalité** (p = 0,224); RF nominalement devant dans 4 protocoles sur 4 |
| 2 — robustesse temporelle | **XGBoost** |
| 3 — calibration | **non concluant** (RF prend Brier, XGBoost+isotonic prend ECE) |
| 4 — rappel au point de fonctionnement | **mixte** (XGBoost+sigmoid : meilleur rappel 0,779; RF+isotonic : meilleur MCC 0,829) |
| 5 — exploitabilité de l'incertitude | **XGBoost, nettement** — sous garantie conforme à 95 % de couverture fraude : 17,8 % de trafic en revue contre **99,8 %** pour RF |
| 6 — latence et empreinte | **XGBoost** (nettement) |

**La règle s'arrête au premier critère qui tranche. Le critère 1 ne tranche pas, le
critère 2 revient à XGBoost : le champion tient.**

**La marge s'est resserrée sur certains critères et élargie sur un autre.** Deux
critères qui soutenaient XGBoost — la calibration et le rappel — sont devenus mixtes une
fois les budgets de réglage égalisés. En revanche, le critère 5 s'est transformé en
écart opérationnel majeur : sous garantie conforme, Random Forest exige 99,8 % de trafic
en revue contre 17,8 % pour XGBoost.

La décision repose désormais sur la **résolution de l'incertitude sous garantie**
(l'argument le plus fort), la **robustesse temporelle**, le **ROC-AUC** (0,974 contre
0,949, écart large et constant) et la **latence** — plus sur la calibration, qui était
pourtant présentée comme le critère le plus lourd de conséquence dans la version
précédente de cette note.

Random Forest reste nominalement devant sur la PR-AUC dans tous les protocoles non
temporels. Une équipe qui placerait la qualité de classement au-dessus de tout pourrait
défendre Random Forest, et ce document le reconnaît explicitement.

---

## 4. Ce que cette décision ne prétend pas

- **Pas une supériorité statistique.** Sur la métrique primaire, RF et XGBoost restent
  indiscernables, et RF est même légèrement devant. C'est écrit ainsi dans le rapport.
- **Le déséquilibre de budget de réglage est corrigé**, par
  `src/benchmarking/tune_finalists_equal_budget.py` (12 configurations chacun, mêmes
  plis, même objectif). Résultat : la PR-AUC conclut toujours à l'égalité (p = 0,224),
  et l'ancien avantage apparent de XGBoost au réglage a disparu — il s'est même inversé.
  La décision tient donc sur les critères 2 à 6, pas sur la PR-AUC.
- **Les configurations réglées à budget égal ne sont pas encore calibrées.** Les
  critères 3 et 5 reposent sur les artefacts calibrés *précédents*. Recalibrer les deux
  nouvelles configurations et refaire ces deux mesures est le prochain contrôle à mener ;
  il pourrait modifier la conclusion.
- **Pas une performance finale.** Tous ces chiffres proviennent de données déjà
  explorées. La partition de référence a servi à des diagnostics ; elle n'est pas un
  test indépendant.
- **Pas une politique métier.** Le seuil, la capacité de revue et les plafonds de
  fausses alertes restent à décider avec le service risque.

---

## 4 bis. Ce qui renverserait cette décision

Pour qu'elle reste auditable, les conditions de son infirmation sont fixées d'avance :

1. ~~Random Forest calibré au budget égal atteint un Brier et un ECE comparables~~
   → **Condition réalisée.** RF calibré prend même le meilleur Brier. Le critère 3 est
   tombé. Le champion a été réexaminé et tient par le critère 2, mais sa marge est
   désormais plus étroite qu'annoncé initialement.
2. **La latence mesurée dans l'environnement Kubernetes rend l'écart négligeable** (par
   exemple si le réseau et la file d'attente dominent les 30 ms d'écart) — le critère 6
   perd son poids.
3. **Le service passe au scoring par lots** — l'avantage de latence de XGBoost sur une
   ligne unique disparaît : en lot de 1 000, l'écart tombe à 0,038 ms contre 0,126 ms
   par ligne, un rapport inchangé mais devenu négligeable en valeur absolue.
4. ~~La prédiction conforme remplace le score de désaccord → le critère 5 disparaît~~
   → **Condition réalisée, avec l'effet inverse de celui anticipé.** Le critère 5 n'a
   pas disparu : il s'est durci en faveur de XGBoost (17,8 % contre 99,8 % de trafic en
   revue pour la même garantie). C'est désormais l'argument central de la décision.

## 5. Conséquences à appliquer

> **Correction du 19 décembre.** Les points 1 et 3 ci-dessous étaient **faux** dans la
> version initiale de ce document, et cette erreur a propagé le défaut qu'ils étaient
> censés fermer. Le texte d'origine est conservé en note pour que le dossier reste
> honnête sur ce qui s'est passé.

1. **Service FastAPI** : `src/service/app.py` chargeait
   `fraud_xgb_sigmoid_calibrated.joblib` par défaut — **l'artefact de novembre, qui n'est
   pas le champion.** Le document affirmait initialement que cette valeur par défaut
   devenait « cohérente avec une décision documentée » : c'était l'inverse. La décision
   retient la configuration **à budget égal**, dont l'artefact est
   `fraud_xgboost_equal_budget_sigmoid_calibrated.joblib`.
   → **Corrigé le 19 décembre** : `DEFAULT_MODEL` pointe désormais sur l'artefact du
   champion, ainsi que le banc de latence, les tests de contrat et la documentation.
   Démarrer le service sans `ML_MODEL_PATH` sert maintenant le bon modèle.
2. **Forcer `n_jobs=1` au chargement du modèle dans le service.** Les deux artefacts
   sont sérialisés avec `n_jobs=4`. Mesuré sur les artefacts du champion et du
   challenger : pour RF cela coûte **194 ms** par requête (313,9 ms contre 119,6 ms),
   tandis que XGBoost y est insensible (60,91 contre 60,89 ms). Le réglage doit rester
   explicite et non hérité du pickle — c'est le cas, via `ML_INFERENCE_THREADS`.
3. **Registre MLflow** : poser l'alias `champion-candidate` — **pas** `production` — sur
   `FinTech-Fraud-Xgboost-Candidate` **version 2**. Le document indiquait initialement la
   **version 1**, qui est l'enregistrement de novembre et ne porte aucune métrique.
   → **L'alias a bien été posé sur la version 2** ; c'est le document qui était en tort.
   La promotion en production attend l'évaluation indépendante.
4. **Conserver Random Forest** comme challenger enregistré, avec ce document comme
   justification de son rang.

## 6. Travaux restants

| Priorité | Action |
|---|---|
| ~~Haute~~ **Fait** | ~~Régler RF et XGBoost au même budget~~ → `reports/benchmarks/equal_budget_tuning/`, égalité confirmée (p = 0,224) |
| ~~Haute~~ **Fait** | ~~Calibrer les deux configurations à budget égal~~ → `reports/calibration/equal_budget_calibration_uncertainty.json`. Critère 3 devenu non concluant, critère 5 confirmé à XGBoost; le champion tient par le critère 2 |
| ~~Haute~~ **Fait** | ~~Prédiction conforme~~ → `reports/uncertainty/conformal_prediction_findings.md`. Garantie vérifiée, et critère 5 renforcé en faveur de XGBoost |
| Moyenne | Rejouer le protocole conforme sur l'artefact **isotonic** : son ECE est meilleur, et la contrainte qui imposait sigmoid disparaît une fois le score de désaccord abandonné |
| ~~Moyenne~~ **Fait** | ~~Rebrancher les scénarios de revue sur la règle conforme~~ → `reports/uncertainty/conformal_review_routing_findings.md`. À capacité et capture égales, le routage conforme coûte **50 fois moins de fausses alertes** que le seuil |
| Moyenne | Les scénarios de `reports/threshold_analysis/` restent calculés avec la configuration de **novembre**, pas celle du champion. Les régénérer ou les marquer comme périmés |
| Moyenne | Remplacer le score de désaccord par une **prédiction conforme** (option explicitement autorisée par la tâche 4) et refaire les scénarios de revue |
| Moyenne | Re-mesurer la latence dans l'environnement Kubernetes avant de fixer un SLO |
