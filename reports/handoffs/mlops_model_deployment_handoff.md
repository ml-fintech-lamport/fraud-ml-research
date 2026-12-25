# Passation MLOps — déploiement et intégration du modèle

## But de la passation

L’ingénieur ML fournit les modèles candidats, leur contrat et leurs résultats. Le rôle MLOps demandé ici est de déployer le service d’inférence et de le relier au service backend/risk-management. Le service ML retourne un score; le backend reste propriétaire de la décision métier `APPROVE`, `BLOCK` ou `REVIEW`.

## État actuel

- Le benchmark des cinq modèles requis est exécuté avec validation croisée stratifiée répétée (5 plis × 3 répétitions).
- Les analyses statistiques sont produites : comparaisons corrigées pour plis répétés, tests Friedman/Wilcoxon demandés (avec leurs limites documentées), correction de Holm, intervalles de confiance et tailles d’effet.
- RF et XGBoost ont des artefacts calibrés candidats, ainsi que des analyses de seuil et d’incertitude.
- Les deux candidats existent en versions locales MLflow :
  - `FinTech-Fraud-Random-Forest-Candidate`, version locale 2, alias local `challenger`;
  - `FinTech-Fraud-Xgboost-Candidate`, version locale 2, alias local `champion-candidate`.
- ⚠️ **Ces numéros sont une numérotation locale** du registre SQLite de ce projet. Ils
  repartiront de zéro après ré-enregistrement sur le serveur MLflow partagé. Ne pas les
  écrire en dur : la version à déployer sera communiquée après le rejeu, et vérifiée avec
  `python src/evaluation/champion_fingerprint.py --check <uri>`.
- Ils sont provisoires, sans alias de production et sans décision de champion. Le test de référence a déjà été consulté pour des diagnostics; les résultats actuels ne sont pas une évaluation finale indépendante.
- Le code FastAPI est présent dans `src/service/app.py`. Il charge actuellement un fichier local `.joblib` au démarrage. Le passage à une URI MLflow partagée dépendra de la mise à disposition de l’instance par DevOps et de l’accès aux artefacts.
- L’état d’installation et de validation du service dans l’environnement de déploiement doit être confirmé; la présence du code ne prouve pas que le conteneur et l’intégration bout en bout fonctionnent.

## Contrat ML v1

- Endpoint de score : `POST /predict`.
- Requête : `transaction_id` et les 29 variables numériques `V1`–`V28` + `Amount`.
- Ne pas envoyer `Class` : c’est la vérité terrain utilisée uniquement pour l’entraînement ou l’évaluation hors ligne.
- `Time` n’appartient pas au contrat v1.
- Réponse :

```json
{
  "transaction_id": "demo-001",
  "prediction": 0,
  "probability": 0.0123,
  "uncertainty": 0.0045,
  "model_version": "xgboost-calibrated-candidate",
  "inference_ms": 3
}
```

Les valeurs ci-dessus illustrent la forme, pas un résultat garanti. `prediction` est une classe calculée avec un seuil configurable, actuellement provisoire. `probability` est le score calibré de fraude. `uncertainty` est un proxy basé sur la dispersion des trois membres calibrés, multiplié par deux et borné entre 0 et 1; ce n’est pas la probabilité que la prédiction soit fausse. La décision métier ne doit pas être codée implicitement dans le modèle ML.

Schémas canoniques :

- `contracts/ml/predict.request.v1.json`
- `contracts/ml/predict.response.v1.json`
- `contracts/ml/features.v1.json`
- `examples/predict_request.v1.json`

Le backend a confirmé qu’il utilisera un simulateur qui transmet les lignes du jeu de données pour fournir les composantes ULB anonymisées. `Class` reste uniquement sur le côté évaluation du simulateur.

## Tâches attendues de MLOps

1. Convenir avec le backend de l’URL réseau du service, du format exact de requête/réponse, des timeouts et du traitement des erreurs (`422`, `5xx`, timeout/indisponibilité).
2. Récupérer l’artefact candidat depuis la source convenue : initialement le fichier `.joblib` fourni pour la démo, puis l’URI de la version enregistrée dans l’instance MLflow partagée lorsque DevOps l’aura livrée. Ne pas supposer que la version locale 2 aura le même numéro dans le registre partagé : la
numérotation repart de zéro sur un nouveau serveur. Charger une **version épinglée**
(`models:/<nom>/<version>`), jamais un alias; l'alias ne vaut que comme repère local.
3. Charger le modèle une fois au démarrage du service et exposer `model_version` de façon fidèle à l’artefact réellement chargé.
4. Construire/mettre à jour l’image du service FastAPI et documenter sa configuration (source du modèle, seuil technique provisoire, ports et dépendances). Ne pas embarquer de secrets dans l’image.
5. Vérifier les probes : `GET /health` pour la vie du processus et `GET /ready` pour confirmer qu’un modèle est chargé.
6. Exposer `GET /metrics` pour Prometheus; le code actuel mesure les requêtes, erreurs, latence d’inférence et distribution du score d’incertitude.
7. Vérifier les appels du backend vers `/predict`, la correspondance des champs, les réponses et les scénarios d’erreur. Faire un essai d’intégration avec l’échantillon convenu, en gardant `Class` hors de la requête.
8. Documenter comment déployer/mettre à jour l’artefact et comment vérifier la version chargée. Toute promotion vers une version de production doit attendre une approbation explicite de l’équipe et une évaluation indépendante.

Le partage de responsabilités proposé : MLOps prend en charge le service d’inférence et son intégration au backend; DevOps prend en charge la plateforme partagée (notamment MLflow, stockage, Kubernetes/accès selon la répartition d’équipe). À confirmer ensemble pour éviter un trou de responsabilité sur l’image, les manifests et le déploiement Kubernetes.

## Ce que l’ingénieur ML fournit

- Fichier candidat `.joblib` et/ou référence de modèle du registre partagé lorsque disponible.
- Contrat et exemple JSON v1.
- Noms des 29 variables, cible exclue de l’inférence, prétraitement inclus dans l’artefact.
- Versions de Python et des bibliothèques dans `requirements.txt`.
- Méthode de calibration et définition de l’incertitude.
- Rapports d’évaluation/statistiques et limites connues.
- Version candidate précise à intégrer, sans alias de production tant que la sélection n’est pas approuvée.

## Références du dépôt

- `src/service/app.py`
- `docs/inference-service.md`
- `reports/handoffs/backend_inference_contract.md`
- `reports/handoffs/mlflow_handoff.md`
- `reports/statistics/benchmark_statistical_analysis.md`
- `reports/threshold_analysis/threshold_policy_tradeoff_report.md` — ⚠️ **périmé**, voir ci-dessous
- `reports/uncertainty/conformal_review_routing_findings.md` — **remplaçant**, sur le champion

> ⚠️ **Avertissement ajouté le 18 décembre.** Le rapport de compromis de seuils a été
> calculé avec les configurations de **novembre**, pas avec le champion à budget égal,
> et sa file de revue est triée par le score de désaccord. **Ne pas en tirer de politique
> de seuil pour le service déployé.** L'analyse refaite sur les prédictions hors pli du
> champion, avec routage conforme, est dans
> `reports/uncertainty/conformal_review_routing_findings.md` : à capacité et capture
> égales, elle coûte environ 50 fois moins de fausses alertes automatiques.
>
> Rappel : aucun seuil métier n'est approuvé, et l'alias `champion-candidate` vaut pour
> l'intégration et les tests de charge, pas pour la production.
