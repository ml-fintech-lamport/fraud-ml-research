# Réponse au DevOps — livrables, points MLflow, validation du champion

Bonjour,

Tes trois points sont traités. Un seul mérite ton attention avant de lancer les tests de
charge : j'ai trouvé un défaut en revalidant le champion, et il t'aurait coûté une
campagne de tests pour rien. Je commence par là.

---

## ⚠️ À lire avant de lancer les tests de charge

**Le service pointait par défaut sur le mauvais modèle.** `src/service/app.py` contenait :

```
DEFAULT_MODEL = models/fraud_xgb_sigmoid_calibrated.joblib      # novembre, PAS le champion
```

Si tu avais démarré le service sans fixer `ML_MODEL_PATH` — c'est-à-dire de la manière la
plus naturelle — tu aurais chargé un artefact de novembre qui n'a jamais été retenu. Et
rien ne t'aurait alerté : le service répond `200`, les réponses sont conformes au
contrat, les probabilités sont plausibles. Tu aurais mesuré, en toute confiance, un
modèle que personne ne compte déployer.

C'est le même défaut « mauvais candidat » que je t'avais signalé pour le registre (v1 vs
v2). Je l'avais corrigé dans le registre, mais il survivait dans le code de service, dans
le banc de latence, dans les tests et dans la documentation. Corrigé partout maintenant :
tout pointe sur `models/fraud_xgboost_equal_budget_sigmoid_calibrated.joblib`, l'artefact
derrière la version 2.

**Conséquence pratique : tu n'as plus besoin de fixer `ML_MODEL_PATH` pour obtenir le bon
modèle.** Le défaut est désormais correct. Le fixer explicitement reste une bonne
pratique.

**Deuxième conséquence, moins agréable : les chiffres de latence que je t'avais envoyés
décrivaient cet artefact de novembre, pas le champion.** Je les ai refaits. Les corrigés
sont plus bas — jette les précédents.

---

## 1. Les deux fichiers — par pull request

Branche poussée : **`deliverables/ml-inference-contract`**, vers `dev`.

Ouverture de la PR :
<https://github.com/ml-fintech-lamport/fraud-ml-research/pull/new/deliverables/ml-inference-contract>

Sept fichiers, dont les deux que tu demandais :

| Fichier | Contenu |
|---|---|
| `contracts/ml/feature_schema.json` | le contrat des 29 features, ordre, types, plages observées |
| `examples/sample_transactions.jsonl` | 200 payloads de requête (20 fraude, 180 légitimes, mélangés) |
| `contracts/ml/predict.request.v1.json`, `predict.response.v1.json` | les enveloppes |
| `examples/predict_request.v1.json`, `predict_response.v1.json` | un exemple travaillé de chaque |
| `contracts/ml/README.md` | comment les lire, et deux pièges |

**Un mot sur la base de la branche.** Je ne suis pas parti de
`feature/devops-mlflow-deliverables`, qui avait déjà été poussée : c'est un commit
orphelin qui embarque tout l'arbre de recherche (138 fichiers) et qui **n'a aucun ancêtre
commun avec `dev`**. GitHub ne sait pas la fusionner, et elle livre bien plus que les
deux fichiers demandés. J'ai donc coupé une branche propre depuis `dev` ; sept fichiers se
relisent, 138 non. L'ancienne reste en place, non fusionnée — à supprimer quand tu veux.

Vérifications sur les 200 payloads : tous parsent, tous portent exactement les 29 features
**dans l'ordre du contrat**, toutes les valeurs sont numériques, 200 identifiants uniques,
et **ni `Time` ni `Class` n'apparaît**.

**Deux points que le README dit explicitement**, parce qu'ils sont faciles à implémenter
de travers dans la passerelle :

- **`Time` n'est pas une entrée du modèle.** Il est dans le dataset source mais encode la
  position d'une ligne dans une capture de 48 h ; il ne transfère pas au trafic réel. Le
  backend ne doit pas le transmettre.
- **`observed_min` / `observed_max` sont de la documentation, pas des bornes de
  validation.** Le service **ne doit pas** rejeter une valeur parce qu'elle sort de la
  plage observée : une vraie transaction hors plage reste une transaction à scorer. Si tu
  veux voir passer ces cas, fais-en une métrique, pas un `400`.

Les payloads **ne portent pas de label** : ce sont des requêtes, pas un jeu d'évaluation.
Ils viennent du holdout simulateur, disjoint de la partition d'entraînement, issu du
dataset public ULB dont `V1`–`V28` sont des composantes principales anonymisées. Rien de
personnel.

## 2. Tes points MLflow

Le détail est dans `reports/handoffs/devops_mlflow_answers.md`. Le résumé :

**Versions et dépendances.** Python **3.14.3**, MLflow **3.18.0**, scikit-learn **1.9.1**,
XGBoost **3.4.1**, NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1. Fichier de dépendances :
**`requirements.txt`** à la racine, entièrement épinglé. Les mêmes épingles sont embarquées
dans chaque version enregistrée (`requirements.txt`, `conda.yaml`, `python_env.yaml`), donc
le serveur peut reconstruire l'environnement sans lire le dépôt.

> À vérifier de ton côté : **Python 3.14 est récent**. `umap-learn` dépend de
> `numba`/`llvmlite`, les plus lents à suivre. Si l'image de la plateforme est sur un
> Python plus ancien, tout tourne sauf les scripts de visualisation — les artefacts de
> modèle ne dépendent que de scikit-learn et XGBoost.

**Runs et taille des artefacts.** **23 runs actifs** (expérience
`FinTech-Fraud-Classification`), **82 Mo** dans `mlruns/`, **2,1 Mo** pour `mlflow.db`,
2 modèles enregistrés × 2 versions.

Deux choses à savoir avant de copier :

- **20 runs sont supprimés « en douceur »** : ils occupent encore la base et le stockage.
  Ce sont des doublons de scripts de journalisation rejoués. Dis-moi si tu veux un
  `mlflow gc` avant copie — je ne l'ai pas lancé de ma propre initiative sur des données
  que tu voudrais peut-être inspecter.
- **Les chemins d'artefacts étaient cassés et je les ai réparés.** L'expérience a été créée
  quand le dossier s'appelait `FinTech-ML` ; MLflow fige l'`artifact_location` absolu en
  base et le renommage ne suit pas. Les 23 runs pointaient vers l'ancien chemin, pendant
  que le dossier du projet contenait une **copie périmée** — qui ne contenait pas le
  champion. Si tu avais copié ce dossier-là pour la migration, tu aurais pris le mauvais
  store, et cela n'aurait échoué qu'au moment de charger la v2. 54 lignes réécrites,
  4 fichiers `MLmodel` corrigés, 23/23 runs résolvent. **Le store est maintenant
  autonome : `mlflow.db` et `mlruns/` se copient ensemble.**

**Format des modèles.** Flavor MLflow **`sklearn`**, qui expose aussi **`python_function`**.
Sérialisation **skops** (défaut MLflow 3.x pour scikit-learn), pas du pickle brut ; les
types de confiance sont inscrits dans chaque `MLmodel` sous `skops_trusted_types`, donc un
`mlflow.sklearn.load_model` ou `mlflow.pyfunc.load_model` standard fonctionne sans
argument supplémentaire. Chaque version porte une **signature** et un **exemple d'entrée**,
donc `mlflow models serve` et l'UI affichent bien les 29 colonnes attendues. Les artefacts
locaux servis par FastAPI sont des **`joblib`** sous `models/` (hors Git) ; j'ai vérifié que
registre et service portent le même estimateur — voir le point 3.

**Contrat d'inférence — confirmé.** **`V1` … `V28` et `Amount`, 29 features, `Time` n'est
pas une entrée.** L'ordre compte et c'est exactement `V1, V2, …, V28, Amount`. Valeurs
**brutes** : la standardisation est dans le pipeline du modèle. Aucune valeur manquante
admise. **Confirmé avec le backend** (`reports/handoffs/backend_inference_contract.md`) ;
la version lisible par machine est le `feature_schema.json` de la PR ci-dessus.

**`mlflow.db` hors de Git — fait.** `.gitignore` exclut `mlflow.db`, `mlflow.db-shm`,
`mlflow.db-wal`, `mlruns/`, `mlartifacts/`, `datasets/`, `models/*.joblib` et `.venv/`.
J'ai aussi exclu un gros fichier d'analyse régénérable
(`calibrated_oof_predictions.csv.gz`, 17,9 Mo). **Le dépôt fait 6,4 Mo pour 139 fichiers.
Aucun secret, aucun identifiant, aucun dataset.**

## 3. Validation du champion

```
models:/FinTech-Fraud-Xgboost-Candidate@champion-candidate     (version 2)
models:/FinTech-Fraud-Random-Forest-Candidate@challenger       (version 2)
```

**Utilise l'alias, pas le numéro de version**, pour qu'un réenregistrement ultérieur ne
casse pas ta configuration. Et **repars bien de la v2** : la v1 des deux noms date du
27 novembre, ne porte aucune métrique, et n'est pas le champion.

**Contrôles refaits aujourd'hui, après la correction du point ⚠️ :**

| Contrôle | Résultat |
|---|---|
| L'alias résout | `champion-candidate` → **version 2**, run `5278043c` |
| Modèle du registre vs artefact champion local, 200 payloads | identiques, écart max **0,0** |
| Artefact chargé par défaut par le service | `fraud_xgboost_equal_budget_sigmoid_calibrated.joblib` ✅ |
| **Service servi vs champion du registre, 200 payloads** | identiques, écart max **0,0** |
| 200 requêtes à travers le service | **200/200 → HTTP 200** |
| `/health`, `/ready` | 200 |
| Suite de tests de contrat | **26 passés** |

La ligne qui compte est la quatrième : **ce que répond le service et ce que contient le
registre sont désormais les mêmes nombres.** Un test de charge contre le service est donc
bien un test de charge du champion. C'était la question que tu posais, et avant
aujourd'hui la réponse était non.

**Latence du champion, refaite sur le bon artefact** (mono-thread, une ligne, score +
incertitude) :

| Mesure | Champion (XGBoost) | Challenger (Random Forest) |
|---|---|---|
| Médiane | **60,9 ms** | 119,6 ms |
| p95 | **66,8 ms** | 158,3 ms |
| p99 | **90,5 ms** | 178,1 ms |
| Score seul, médiane | 30,4 ms | 61,7 ms |
| Taille de l'artefact | **0,67 Mo** | 4,88 Mo |
| Débit par lots de 1000 | **27 300 lignes/s** | 6 170 lignes/s |

**Ne transforme pas ces chiffres en SLO** — c'est un portable de développement, à
remesurer dans la plateforme, comme convenu. J'ignorerais complètement le temps de
chargement : il a varié de 0,07 s à 1,72 s entre deux exécutions, uniquement selon le cache
disque.

**Une nuance qui a changé avec la correction.** Je t'avais dit de laisser
`ML_INFERENCE_THREADS=1` parce qu'un estimateur picklé embarque son `n_jobs=4` et passe
alors son temps à distribuer des threads sur une requête d'une ligne. **C'est vrai pour le
challenger Random Forest** (314 ms tel quel contre 120 ms mono-thread), **mais le champion
XGBoost y est quasi indifférent** (60,91 ms contre 60,89 ms). Garde `1` quand même — c'est
le défaut et c'est correct — mais ce n'est plus un piège pour le modèle que tu vas servir.

**Ce que l'alias autorise, précisément :**

- ✅ intégration et tests de charge ;
- ❌ **pas** la production. L'évaluation finale indépendante n'a pas été exécutée et aucun
  seuil métier n'est validé avec l'équipe risque. C'est pour cela que l'alias dit
  *candidate* et qu'aucun stage n'est positionné.

---

## Ce qu'il me reste, et ce que j'attends de toi

De mon côté : rejouer le protocole conformal sur l'artefact isotonic, reconstruire les
scénarios de revue humaine, et couvrir les scripts ML par des tests — seul le service l'est
aujourd'hui.

De toi :

- **`MLFLOW_TRACKING_URI`** quand le serveur est prêt ; les 9 scripts le lisent déjà et
  retombent sur le SQLite local s'il est absent — j'ai testé dans les deux sens. La
  procédure est écrite : `reports/handoffs/mlflow_migration_runbook.md`.
- une décision sur le **`mlflow gc`** avant migration ;
- la **latence remesurée dans la plateforme**, avant qu'un SLO ne soit écrit nulle part.

Un rappel sur la migration, parce qu'il surprend : **elle tourne depuis mon dossier de
travail, pas depuis un clone neuf.** Quatre scripts ont besoin de `datasets/creditcard.csv`,
de `calibrated_oof_predictions.csv.gz` et des `models/*.joblib`, tous volontairement hors
de Git. Un clone a le code et les rapports, pas ces entrées.

Merci,
Alaa
