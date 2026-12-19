# Message à envoyer au DevOps — hébergement MLflow

Bonjour,

Merci pour les accès GitHub. De mon côté tout est prêt pour la bascule vers l'instance
partagée, il ne me manque que tes paramètres.

**Ce que j'attends de toi**
- l'URL à utiliser comme `MLFLOW_TRACKING_URI`
- le mode d'authentification et comment le fournir sans écrire de secret dans Git
- le backend de métadonnées (PostgreSQL recommandé) et le stockage d'artefacts (S3/MinIO
  ou volume persistant), avec les droits d'accès des services autorisés

**Ce que je ferai à réception**, en cinq étapes déjà scriptées et testées :
1. pointer `MLFLOW_TRACKING_URI` vers le serveur
2. créer/sélectionner l'expérience `FinTech-Fraud-Classification`
3. rejouer les scripts de journalisation
4. réenregistrer le champion dans le registre partagé
5. transmettre au MLOps l'URI du modèle enregistré

Les 9 scripts concernés lisent déjà `MLFLOW_TRACKING_URI` ; je l'ai vérifié dans les deux
sens avec une base jetable, sans toucher à la base locale.

**Deux corrections au plan tel qu'il a circulé** — elles comptent, sinon la migration
échouera :

1. **La migration doit tourner depuis mon dossier de travail, pas depuis un clone neuf.**
   Quatre scripts ont besoin de fichiers volontairement exclus de Git :
   `datasets/creditcard.csv`, `calibrated_oof_predictions.csv.gz` et `models/*.joblib`.
   Un clone a le code et les rapports, pas ces entrées.
2. **Le script d'enregistrement est `register_champion_candidate.py`**, pas
   `register_candidate_models.py` : ce dernier enregistre les artefacts de novembre, qui
   ne sont pas le champion. Il refuse maintenant de tourner sans `--force`.

Le détail complet est dans `reports/handoffs/mlflow_migration_runbook.md`.

**Trois points à connaître pour tes tests de charge**
- Le champion est la **version 2** dans le registre, sous l'alias `champion-candidate`.
  La version 1 datait de novembre et ne portait aucune métrique : merci de bien repartir
  de la v2.
- L'alias vaut pour l'intégration et les tests de charge, **pas pour la production** :
  aucun seuil métier n'est approuvé à ce stade.
- Latence mesurée sur ma machine, mono-thread : **médiane 60,9 ms, p95 66,8 ms, p99
  90,5 ms**, artefact 0,67 Mo. Ces chiffres sont à re-mesurer dans Kubernetes avant tout
  SLO — ils ne reflètent pas ton environnement.

Les livrables que tu avais demandés (`sample_transactions.jsonl` et `feature_schema.json`)
partent par pull request vers `dev`.

Merci,
Alaa
