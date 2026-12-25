# Passation DevOps — MLflow partagé

## Pourquoi cette note

La partie ML Engineer / Data Science (entraînement, benchmarking, analyses statistiques et journalisation MLflow) est prise en charge par l’ingénieur ML. Le DevOps est sollicité pour fournir l’instance MLflow partagée et son stockage durable. Il n’est pas attendu du DevOps qu’il choisisse le modèle ou interprète les tests statistiques.

## MLflow en quelques mots

MLflow est le carnet de laboratoire et le registre de modèles du projet :

- **Tracking** conserve les paramètres, métriques, versions de code/données et artefacts d’une expérience.
- **Artifacts** conserve les fichiers attachés aux runs : CSV, rapports, modèles, exemples et signatures.
- **Model Registry** garde les versions nommées des candidats et leur statut. Un modèle enregistré n’est pas automatiquement validé ni déployé.

Le code ML utilise MLflow pour écrire et relire les expériences. Le DevOps fournit et maintient l’instance partagée, son backend de métadonnées, son stockage d’artefacts et son accès depuis les environnements de l’équipe.

## État actuel du projet ML

- Nom d’expérience : `FinTech-Fraud-Classification`.
- Les expériences incluent le benchmark répété 5 plis × 3 répétitions des cinq modèles, des analyses statistiques et des scénarios de seuil/revue pour RF et XGBoost.
- Les résultats Friedman/Wilcoxon et l’analyse corrigée pour plis répétés sont documentés dans `reports/statistics/`.
- Les scénarios seuil/revue et leur frontière de Pareto sont dans `reports/threshold_analysis/`.
- ⚠️ `reports/threshold_analysis/` est **périmé** : calculé avec les configurations de novembre, pas le champion, et file de revue triée par le score de désaccord. Lire `reports/uncertainty/conformal_review_routing_findings.md` à la place.
- Deux artefacts calibrés ont été enregistrés comme **candidats locaux** dans le registre :
  - `FinTech-Fraud-Random-Forest-Candidate`, version locale 2, alias local `challenger`;
  - `FinTech-Fraud-Xgboost-Candidate`, version locale 2, alias local `champion-candidate`.
- ⚠️ **Numérotation locale**, propre au registre SQLite de ce projet : elle repartira de
  zéro sur le serveur partagé. La version à déployer sera donnée après le rejeu des
  scripts, et vérifiée avec `champion_fingerprint.py --check`.
- Le champion a été **sélectionné** (voir `reports/model_selection/champion_decision.md`),
  mais il reste un **candidat** : aucun alias de production ni stage n'existe, et
  l'évaluation finale indépendante n'a pas été exécutée. L'alias `champion-candidate` est
  un repère local; aucun alias `champion` ou `production` ne doit être créé sur le serveur
  partagé.
- Pour l’instant, le tracking URI utilise la base SQLite locale `mlflow.db`; les artefacts et le registre sont donc liés à l’environnement du projet, pas à un serveur d’équipe.
- Le contrat d’inférence v1 prend `V1`–`V28` et `Amount`. `Class` reste une étiquette d’évaluation et n’est jamais envoyée au service `/predict`.

Le MLflow local est une preuve de fonctionnement et un historique utile, mais il ne constitue pas le serveur partagé. Le compte SQLite et le répertoire local d’artefacts ne doivent pas être considérés comme le stockage durable de l’équipe.

## Ce qui est demandé au DevOps

Merci de proposer et configurer dans l’environnement convenu (par exemple Kubernetes de l’équipe) :

1. Un serveur MLflow joignable par les postes/scripts ML et, si requis, par le service de déploiement.
2. Un backend persistant pour les métadonnées MLflow (PostgreSQL recommandé pour le partage multi-utilisateur; SQLite peut rester une option temporaire de démonstration).
3. Un stockage durable des artefacts (par exemple stockage objet compatible S3/MinIO ou volume persistant administré), avec sauvegarde/rétention décidée par l’équipe.
4. L’URL de suivi à utiliser comme `MLFLOW_TRACKING_URI`, le mode d’authentification, les certificats/ingress si nécessaire, et le mécanisme sécurisé de fourniture des identifiants.
5. Les instructions pour que les services autorisés accèdent aux artefacts enregistrés, sans mettre de secrets dans Git ni dans les fichiers Markdown.
6. Les paramètres d’exploitation utiles : espace/namespace, limites de ressources, persistance, sauvegarde et personne à contacter en cas d’indisponibilité.

Le choix exact de PostgreSQL, MinIO/S3, PVC, ingress et authentification dépend de l’infrastructure de l’équipe; merci de confirmer le modèle retenu et les variables de configuration attendues.

## Après réception de l’instance partagée

L’ingénieur ML fera les opérations suivantes :

1. Définir `MLFLOW_TRACKING_URI` dans son environnement local (sans inscrire d’identifiants dans Git).
2. Créer/sélectionner l’expérience partagée `FinTech-Fraud-Classification`.
3. Relancer les scripts de journalisation sur l’instance partagée, notamment `src/statistics/log_benchmark_to_mlflow.py`, `src/statistics/log_friedman_wilcoxon_to_mlflow.py`, `src/statistics/log_threshold_statistics_mlflow.py` et `src/statistics/log_threshold_tradeoffs_to_mlflow.py`.
4. Réenregistrer les artefacts calibrés candidats à partir des fichiers locaux, avec `src/statistics/register_candidate_models.py`, en vérifiant les noms/versions créés dans le registre partagé.
5. Transmettre au MLOps l’URI du modèle enregistré et les références nécessaires pour l’intégration.

La base locale ne sera pas copiée aveuglément sur le serveur. Les scripts réimportent les résultats et artefacts à partir des fichiers du dépôt. Les versions du registre partagé peuvent donc avoir des numéros différents des versions locales; il faudra noter les nouvelles versions.

## Responsabilités proposées

- **DevOps :** hébergement, persistance, sécurité d’accès, sauvegardes, disponibilité et URI du serveur MLflow partagé.
- **Ingénieur ML / Data Science :** entraînement/analyses, paramètres et métriques loggés, artefacts, versions candidates et documentation scientifique.
- **MLOps / déploiement :** récupération de la version candidate retenue et son chargement dans le service d’inférence.

Aucun modèle ni alias de production ne doit être promu sur la seule base de cette passation. L’évaluation finale indépendante et les critères d’acceptation restent à valider.

## Références

- `reports/handoffs/mlflow_handoff.md`
- `reports/statistics/benchmark_statistical_analysis.md`
- `reports/threshold_analysis/threshold_policy_tradeoff_report.md` — ⚠️ périmé
- `reports/uncertainty/conformal_review_routing_findings.md` — remplaçant
- `src/statistics/log_benchmark_to_mlflow.py`
- `src/statistics/register_champion_candidate.py` — ⚠️ **et non** `register_candidate_models.py`, qui enregistre les artefacts de novembre
- `reports/handoffs/mlflow_migration_runbook.md`
- `docs/inference-service.md`
