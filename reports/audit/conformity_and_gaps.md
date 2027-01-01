# Audit du périmètre ML — conformité au cahier des charges et écarts

Audit du dossier au 18 décembre 2026, limité au périmètre de l'ingénieur ML :
tâches 2 (benchmarking), 3 (validation statistique), 4 (quantification de
l'incertitude), 5 (MLflow/MLOps) et 6 (service FastAPI) du sujet. Les tâches 1, 7
à 11 relèvent des autres rôles et ne sont évaluées ici que par leur interface.

---

## 1. Conformité tâche par tâche

### Tâche 2 — Benchmarking empirique de classification

| Exigence | État |
|---|---|
| Jeu de données fraude/risque financier | **Conforme** — ULB credit-card, 284 807 lignes, 492 fraudes |
| Logistic Regression | **Conforme** |
| Random Forest | **Conforme** |
| Gradient Boosting / XGBoost | **Conforme** |
| SVM | **Conforme** — `LinearSVC`, voir réserve ci-dessous |
| MLP | **Conforme** |
| Accuracy, Precision, Recall, F1 | **Conforme** |
| ROC-AUC, PR-AUC | **Conforme** |
| MCC | **Conforme** |
| Calibration | **Conforme** — sigmoid, fiabilité, ECE, Brier (RF et XGBoost) |
| **Temps d'inférence** | **MANQUANT** — seul `fit_seconds` est enregistré |

**Réserve sur SVM.** Le sujet demande « SVM ». Le dossier fournit `LinearSVC`, donc un
SVM à noyau linéaire. C'est défendable sur 227 000 lignes (un SVC à noyau RBF y est
impraticable), mais ce choix doit être **écrit et justifié** dans le rapport final,
sinon un correcteur le lira comme une exigence contournée. La justification est
solide : coût quadratique du noyau, et `LinearSVC` ne produit pas de probabilité, ce
qui est déjà documenté.

### Tâche 3 — Validation statistique

| Exigence | État |
|---|---|
| Expériences répétées / CV multi-graines | **Conforme** — 5 plis × 3 répétitions, plis partagés entre modèles |
| Test de Friedman | **Conforme** |
| Test de Wilcoxon | **Conforme** — post-hoc apparié |
| Correction de Holm | **Conforme** — par métrique, sur 10 paires, plus Holm inter-métriques sur les Friedman |
| Intervalles de confiance | **Conforme** — IC simultanés Bonferroni à 95 % |
| Tailles d'effet | **Conforme** — Cohen dz, Kendall W, corrélation rang-bisériale |

Cette partie dépasse ce qui est demandé : la correction de variance de Nadeau–Bengio
pour CV répétée, et la mention explicite que les p-values Friedman/Wilcoxon restent
nominales à cause de la dépendance des plis, sont du niveau attendu d'une publication.
À conserver telle quelle.

### Tâche 4 — Quantification de l'incertitude

| Exigence | État |
|---|---|
| Calibration | **Conforme** |
| Ensembles | **Conforme** — désaccord entre 3 modèles de pli calibrés |
| Bootstrap | Non fait (une des quatre options, non obligatoire) |
| Prédiction conforme | Non fait (une des quatre options, non obligatoire) |
| Intégration au processus de décision | **Conforme en conception** — scénarios de capacité de revue 0/1/2/5/10 % |

**Faiblesse réelle.** Le score de désaccord est très dégénéré : pour Random Forest, le
p50 et le p90 sont **la même valeur** (5,07 × 10⁻⁵), et seules 1 334 valeurs distinctes
apparaissent sur 56 746 lignes. Trier la file de revue par ce score revient donc en
grande partie à trier des ex æquo, c'est-à-dire arbitrairement. XGBoost est moins
touché (4 805 valeurs distinctes) mais le problème est de même nature. Les fichiers de
calibration le reconnaissent déjà.

> **Précision apportée le 18 décembre.** Ces comptages de valeurs distinctes sont faits
> après arrondi. Mesuré à pleine précision sur les hors-pli du champion, le problème
> n'est **pas** le même selon le modèle : Random Forest a bien 98,2 % de lignes ex æquo
> et remplit 82 % d'une file à 10 % de capacité arbitrairement; le champion XGBoost n'en
> a que 3,2 % et sa file est ordonnée — mais sur des écarts relatifs de 5,5 × 10⁻⁷, donc
> sans contenu informatif. Voir
> `reports/uncertainty/conformal_review_routing_findings.md`.

**Recommandation.** Le sujet autorise explicitement la prédiction conforme. Un
*Mondrian conformal predictor* par classe donnerait une région d'abstention avec une
garantie de couverture, au lieu d'un score de désaccord à l'échelle non interprétable,
et lèverait la faiblesse la plus visible du dossier sur cette tâche.

### Tâche 5 — MLflow et MLOps

| Exigence | État |
|---|---|
| Suivi d'expériences | **Conforme** — expérience `FinTech-Fraud-Classification`, 18 runs |
| Métriques, paramètres, artefacts | **Conforme** |
| Versions de modèles | **Conforme** — 2 modèles enregistrés, version 1 chacun |
| Pipeline Entraînement → Évaluation → Validation statistique | **Conforme** |
| → Model Registry | **Conforme** — candidats enregistrés, sans alias de production (volontaire) |
| → Déploiement | **Partiel** — voir ci-dessous |

**Répartition MLflow confirmée avec l'équipe :**

- **ML Engineer / Data Scientist** — tracer les entraînements et analyses (paramètres,
  métriques, rapports, artefacts), gérer les versions candidates et documenter les
  résultats, sur MLflow local. *Fourni.*
- **DevOps** — héberger et maintenir le serveur partagé, le stockage, les accès et la
  persistance. *Hors périmètre ML.*
- **MLOps / déploiement** — récupérer la version candidate approuvée et l'utiliser dans
  le service déployé. *Hors périmètre ML.*

**Réserve de traçabilité.** L'organisation GitHub existe et le dépôt peut être poussé à
tout moment ; ce dossier de travail local n'est cependant pas une copie de travail Git,
si bien que les runs MLflow produits ici n'enregistrent aucun `source` ni hash de
commit. Dès que le dossier sera rattaché au dépôt de l'organisation, les runs suivants
porteront cette information automatiquement. Les runs déjà écrits resteront sans
version de code : si cela importe pour le rapport final, il suffira de rejouer les
scripts une fois le rattachement fait.

### Tâche 6 — Service FastAPI

**Partage du périmètre confirmé avec l'équipe :** le développement de l'API et son
intégration sont pris en charge par le responsable backend. Du côté ML, la livraison
attendue est le service d'inférence candidat, son contrat versionné et l'artefact
calibré — tous trois fournis. La conteneurisation et l'intégration Spring ne sont pas
des écarts de ce périmètre.

| Exigence | État |
|---|---|
| Déploiement du modèle sélectionné | **Fourni côté ML** — le code charge un `.joblib` local |
| Retour : prediction | **Conforme** |
| Retour : probability | **Conforme** |
| Retour : uncertainty | **Conforme** |
| Retour : model_version | **Conforme** |
| Intégration au service Spring risk-management | **Contrat prêt**; l'intégration est pilotée par le responsable backend |

Qualité du code du service : solide. Validation stricte du schéma (`extra="forbid"`,
rejet des champs manquants ou inconnus, contrôle de finitude), `/health`, `/ready`,
`/metrics` Prometheus avec histogrammes de latence et d'incertitude. C'est
directement exploitable pour les tâches 8 et 10.

---

## 2. Défauts relevés

### Corrigés au cours de cet audit

| Défaut | Portée |
|---|---|
| 9 fichiers de métadonnées référençaient l'ancien nom de projet `FinTech-ML` | traçabilité |
| 6 chemins d'artefacts de calibration pointaient vers des fichiers renommés et donc inexistants | traçabilité |
| Phrases dupliquées jusqu'à 4 fois dans `uncertainty_definition` et `limitations` des deux fichiers de calibration | lisibilité |
| `reports/README.md` omettait `model_selection/` et `evaluation/` | navigation |
| Finalistes réglés à budgets inégaux (XGBoost 6 configurations, RF 4), par deux scripts différents, chacun revalidé sur 3 plis seulement | **comparaison déloyale** — remplacé par `src/benchmarking/tune_finalists_equal_budget.py`, 12 configurations chacun sur 15 plis ; l'avantage apparent de XGBoost au réglage s'est révélé inexistant |
| Aucun champion déclaré | **bloquait les tâches 5 et 6** — réglé par `reports/model_selection/champion_decision.md` |
| Temps d'inférence jamais mesuré | **exigence explicite de la tâche 2** — réglé par `src/evaluation/measure_inference_latency.py` |
| `/predict` renvoyait **500 au lieu de 422** sur toute violation de contrat : `exc.errors()` contient l'objet `ValueError` d'origine, non sérialisable, donc la réponse 422 échouait elle-même à s'afficher | **défaut fonctionnel du service** — corrigé, et 8 cas verrouillés par `tests/test_service_contract.py` |
| Les artefacts héritaient de `n_jobs=4` du pickle, non écrasé par le service : 250 ms par requête pour RF au lieu de 89 ms | **latence** — `ML_INFERENCE_THREADS` désormais explicite, défaut 1 |
| `docs/inference-service.md` affirmait que l'API n'avait jamais été lancée faute de FastAPI installé | affirmation devenue fausse |

Tous les chemins d'artefacts enregistrés résolvent désormais, et sont relatifs à la
racine du dépôt plutôt qu'absolus — ce qui les rend valides après clonage.

### Restant à traiter

| # | Défaut | Gravité | Nature |
|---|---|---|---|
| 1 | Dépôt Git absent | **Haute** | bloque traçabilité et CI/CD |
| 4 | Les deux configurations réglées à budget égal ne sont pas encore calibrées | **Haute** | les critères de calibration et d'incertitude du choix du champion reposent encore sur les artefacts précédents |
| 5 | ~~Le service charge XGBoost sans champion déclaré~~ | — | **résolu** : la valeur par défaut est désormais cohérente avec une décision documentée |
| 6 | Score d'incertitude dégénéré (massif chez RF, non informatif chez le champion) | Moyenne | **résolu** : routage conforme, `reports/uncertainty/` |
| 7 | Le réglage de RF ne vit que dans `reports/archive/exploratory_scripts/` | Moyenne | le flux « final » n'est pas reproductible pour RF |
| 8 | Tests automatisés : le service est couvert (9 tests), **les scripts ML ne le sont pas** | Moyenne | exigé par la tâche 11 |
| 9 | ~~Aucun `Dockerfile` pour le service ML~~ | — | **hors périmètre ML** : conteneurisation et intégration prises en charge par le backend/DevOps |
| 10 | La déduplication ignore que `Time` n'est pas une variable du modèle | Faible | 8 063 lignes restent dupliquées sur les features ; **aucune n'est une fraude**, donc sans effet sur PR-AUC ni rappel. À documenter, pas forcément à changer. |
| 11 | `inference_ms` est un entier : toute latence sous la milliseconde est rapportée comme 0 | Faible | l'histogramme Prometheus couvre le besoin réel |

> **Ajout du 27 décembre.** Cet audit portait sur la conformité des tâches 2 à 6 et ne
> mentionnait nulle part l'écart le plus important du dossier : **aucune évaluation finale
> sur un jeu resté intact n'a eu lieu**, et la partition de test de référence ne peut plus
> en tenir lieu puisqu'elle a alimenté un critère de la règle de départage du champion.
> Ce n'est pas un défaut de mise en œuvre — il manque une donnée, pas une procédure — mais
> il conditionne la lecture de tous les chiffres mesurés sur cette partition. Portée,
> inventaire des usages et formulations soutenables :
> `reports/evaluation/independent_evaluation_limitation.md`.

### Ce qui n'est pas un défaut

Trois choix pourraient passer pour des manques et sont en réalité corrects, à condition
d'être défendus par écrit :

- **Aucun champion à ce stade.** Le dossier refuse de déclarer un gagnant parce que
  RF et XGBoost ne sont pas séparables statistiquement. C'est de la rigueur, pas de
  l'indécision. Il faut maintenant une **règle de départage déclarée**, pas un
  abandon de la rigueur.
- **`Time` exclu des variables.** Correct : c'est un horodatage relatif au premier
  enregistrement, sans équivalent à l'inférence.
- **Pas de SMOTE en v1.** Décision documentée, appuyée par des mesures
  (`reports/benchmarks/imbalance_strategies/`) et consignée comme fiche de décision
  (`reports/model_selection/imbalance_handling_decision.md`), qui écrit aussi ce que le
  pipeline fait réellement contre le déséquilibre : pondération dans la perte, puis
  calibration.

---

## 3. Priorités

1. ~~Calibrer les deux configurations réglées à budget égal~~ → **fait**
   (`reports/calibration/equal_budget_calibration_comparison.csv`). Le critère
   calibration en est ressorti **non concluant**, et la note du champion a été corrigée
   en conséquence.
2. ~~Remplacer le score de désaccord par de la prédiction conforme, puis rebrancher les
   scénarios de revue~~ → **fait** (`reports/uncertainty/`). À capacité et capture
   égales, le routage conforme coûte **50 fois moins de fausses alertes** que le seuil.
   Reste : les scénarios de `reports/threshold_analysis/` sont calculés avec la
   configuration de **novembre**, pas celle du champion — à régénérer ou à marquer
   comme périmés.
3. ~~Tâche 7 — projections PCA / t-SNE / UMAP~~ → **fait**
   (`reports/visualization/`). Les trois projections, la coloration par issue hors pli
   et le CSV de coordonnées destiné au frontend sont produits. L'intégration au tableau
   de bord React reste du ressort du frontend.
4. ~~Rejouer le protocole conforme sur l'artefact isotonic~~ → **fait**
   (`reports/uncertainty/conformal_prediction_findings.md` §10). Les deux honorent la
   garantie et aucun ne domine sur le routage ; l'isotonic calibre 1,8 fois mieux (ECE).
   **Recommandation : passer à isotonic.** Non appliqué : cela touche l'artefact servi et
   relève d'une décision d'équipe.
5. ~~Tests sur les scripts ML eux-mêmes~~ → **fait** : `tests/test_ml_methods.py`,
   17 tests sur la garantie conforme, la comptabilité du routage, la correction de Holm,
   le rééchantillonnage et le cadrage des figures. 26 tests au total. Vérifiés par
   mutation : casser le `+1` du quantile conforme, ou laisser une décision automatique
   primer sur la revue, les fait échouer.
6. ~~Rattacher le dossier au dépôt GitHub~~ → **en cours** : dépôt
   `ml-fintech-lamport/fraud-ml-research`, import initial puis PR pour les livrables
   DevOps.
7. Enregistrer le champion au registre MLflow → **fait** : les v1 de novembre ne
   contenaient pas le champion et ne portaient aucune métrique. Les v2 sont enregistrées
   avec signature, exemple d'entrée, métriques et note de décision, sous les alias
   `champion-candidate` et `challenger` (`reports/handoffs/mlflow_registry_state.json`).
8. Re-mesurer la latence dans l'environnement Kubernetes avant de fixer un SLO
   (coordination DevOps).
9. Basculer sur le MLflow partagé dès réception de `MLFLOW_TRACKING_URI` — procédure
   écrite et prérequis vérifiés (`reports/handoffs/mlflow_migration_runbook.md`; les 8
   scripts lisent la variable, bascule testée dans les deux sens). Reste à décider avec
   le DevOps du sort des 20 runs supprimés encore présents dans la base.

**Corrigé le 18 décembre — chemins du magasin d'artefacts.** L'expérience ayant été créée
sous l'ancien nom de dossier `FinTech-ML`, les 23 runs pointaient vers ce dossier, tandis
que le projet contenait une copie figée au renommage — copie qui ne contenait pas le
champion. 54 lignes réécrites dans la base, 4 fichiers `MLmodel` corrigés, magasin réel
(82 Mo) rapatrié. Vérifié : 23/23 runs résolvent, champion et challenger se rechargent
depuis leurs alias à l'identique. Sauvegardes conservées (`mlflow.db.backup-*`,
`mlruns.stale-before-pathfix/`), toutes deux exclues de Git.

Résolus au cours de cet audit : la latence d'inférence, le budget de réglage inégal, la
déclaration du champion, le 500 au lieu du 422, le `n_jobs` hérité, la question
« prédit ou mémorise », la quantification de l'incertitude sous garantie, la tâche 7, la calibration à budget
égal, et l'enregistrement du champion au registre.
