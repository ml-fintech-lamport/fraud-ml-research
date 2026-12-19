# Réponse au DevOps — PR, runbook, versions, format, registre

Bonjour,

Tout est traité. Trois précisions sur ta procédure avant le reste : une qui t'épargne du
travail, une qui t'aurait fait perdre un fichier, une qui aurait cassé ton image.

---

## 1. Les PR — ta procédure n'était pas nécessaire pour le livrable que tu attends

`origin/main` et `origin/dev` **pointent sur le même commit** (`3457341`). La branche des
livrables, `deliverables/ml-inference-contract`, a donc **déjà un ancêtre commun avec
`main`** :

```
$ git merge-base origin/main deliverables/ml-inference-contract
3457341
```

Je l'avais coupée depuis `dev` ; comme `dev` et `main` sont le même commit, elle se
fusionne dans `main` telle quelle. **Pas de `--allow-unrelated-histories`, pas de conflit,
rien à réécrire.** Tu peux supprimer `dev` sans risque. PR ouverte vers `main`.

Petite correction au passage : GitHub n'empêche pas *d'ouvrir* une PR entre historiques
disjoints — il affiche tout l'arbre en ajout et c'est le **bouton de fusion** qui refuse.
La nuance compte, parce qu'elle change le diagnostic.

### Ta commande de résolution visait les mauvais fichiers

J'ai simulé ta fusion avant de la faire. Résultat :

```
CONFLICT (add/add): Merge conflict in README.md
=== FICHIERS EN CONFLIT ===
README.md
```

**Un seul conflit, et ce n'est aucun des deux fichiers que tu cites.**
`.github/CODEOWNERS` et `.github/pull_request_template.md` n'existent pas sur mes
branches : ils arrivent proprement depuis `main`. Ta commande, exécutée telle quelle,
répond `Updated 0 paths from the index` — elle ne fait rien.

Le risque était que j'applique ta règle au fichier qui bloque vraiment. Sur `README.md`,
`--theirs` = la version de `main` = **51 octets** :

```
# fraud-ml-research
Fraud MLOps platform - role p2
```

contre **20,9 Ko** côté projet. J'aurais effacé tout le README. Je l'ai donc résolu **à la
main** : j'ai gardé le mien et replié ton identifiant de dépôt dans le titre, pour ne rien
perdre de ton côté non plus.

## 2. Le runbook — poussé

`feature/ml-fraud-pipeline` est à jour sur le distant, fusionnée avec `main`, et porte
`reports/handoffs/mlflow_migration_runbook.md`.

Elle porte aussi un correctif que tu dois connaître avant de construire ton image — voir
le point 3.

## 3. Python, format du modèle, et ce qu'il faut vraiment épingler

**Python : 3.14.3.**

**Format : les deux coexistent**, et ta question « joblib seul, ou saveur MLflow ? » n'a
pas de réponse unique — il faut que tu choisisses, parce que tes dépendances changent :

| Voie | Ce que tu charges | Ce que l'image doit contenir |
|---|---|---|
| Registre MLflow | saveur `sklearn`, sérialisation **skops** (pas du pickle) | `mlflow` + sklearn + xgboost + **numpy + scipy** |
| Artefact local | un `.joblib` simple | sklearn + xgboost + **numpy + scipy**, sans `mlflow` |

Chaque version du registre porte une signature et un exemple d'entrée, et ses types de
confiance sont inscrits dans le `MLmodel` sous `skops_trusted_types` — donc un
`mlflow.sklearn.load_model` ou `mlflow.pyfunc.load_model` standard fonctionne sans
argument supplémentaire.

> ⚠️ **Épingler scikit-learn et xgboost ne suffit pas.** Un estimateur sklearn sérialisé
> embarque des objets **numpy et scipy** : si ces deux-là dérivent, le chargement peut
> échouer, ou pire, réussir en silence avec un comportement différent. Épingle aussi :
>
> ```
> numpy==2.5.5
> scipy==1.18.1
> scikit-learn==1.9.1
> xgboost==3.4.1
> ```

### ⚠️ Et surtout : le nom du bon artefact

En revalidant le champion, j'ai trouvé que **le service pointait par défaut sur le mauvais
modèle**. `src/service/app.py` contenait :

```
DEFAULT_MODEL = models/fraud_xgb_sigmoid_calibrated.joblib      # novembre, PAS le champion
```

Démarré sans `ML_MODEL_PATH` — c'est-à-dire de la manière la plus naturelle — le service
chargeait un artefact de novembre jamais retenu, et **rien ne l'aurait signalé** : HTTP
200, réponses conformes au contrat, probabilités plausibles. Tes tests de charge auraient
mesuré un modèle que personne ne compte déployer.

C'est corrigé partout (service, banc de latence, tests, documentation). **Le nom à retenir
pour ton image :**

```
models/fraud_xgboost_equal_budget_sigmoid_calibrated.joblib
```

Si tu construis ton image en référençant `fraud_xgb_sigmoid_calibrated.joblib`, tu
reproduis le défaut chez toi.

Conséquence annexe : les chiffres de latence que je t'avais envoyés décrivaient cet
artefact de novembre. Refaits sur le champion, mono-thread, une ligne, score +
incertitude : **médiane 60,9 ms, p95 66,8 ms, p99 90,5 ms**, artefact **0,67 Mo**,
**27 300 lignes/s** par lots de 1000. À remesurer chez toi avant tout SLO.

## 4. Serveur et identifiants

Entendu pour le réseau privé et les identifiants par message privé. Je les prendrai par
**variables d'environnement**, jamais dans un fichier du dépôt. Les neuf scripts
(`log_*` × 7, `register_*` × 2) lisent déjà `MLFLOW_TRACKING_URI` et retombent sur le
SQLite local s'il est absent — testé dans les deux sens.

## 5. Numérotation et version épinglée — d'accord

Tu as raison sur les deux points, et sur le second tu as raison **contre** ce que je
t'avais recommandé : épingler une version immuable est plus sûr que suivre un alias pour
un déploiement. Je te transmettrai **nom, version et `run_id`** après réinscription sur le
serveur partagé.

L'écart `champion` / `champion-candidate` devient donc sans objet, puisque tu ne lis pas
l'alias. Un seul garde-fou à tenir : **que personne ne crée un alias nommé `champion` sur
le serveur partagé** — le backend croirait lire un modèle validé pour la production, ce
qu'il n'est pas.

### Ce que je peux te donner tout de suite, malgré la renumérotation

Tu attends « nom, version, run_id » après réinscription. Le nom, je l'ai ; la version et
le `run_id`, **personne ne les a encore** — mais ils ne sont pas ce dont tu as réellement
besoin, et je peux te donner mieux dès maintenant.

Un numéro de version et un `run_id` sont des propriétés **d'un registre**, pas d'un
modèle. Ils ne te disent pas que le modèle déployé est celui qui a été retenu : c'est
exactement par là que le défaut précédent est passé. Trois choses, elles, survivent à
n'importe quelle migration :

| Invariant | Valeur |
|---|---|
| Nom enregistré | `FinTech-Fraud-Xgboost-Candidate` |
| sha256 de l'artefact | `1fe0c5f92cef2383f88a5228faeffb4bcce1039d3bf640e20c1fb3237434d4ac` |
| **Empreinte de prédiction** | `193686abac12bcd915544cb8c538fbee8dbe08bf8ab036860768317a4e421e83` |

La troisième est la bonne : c'est le sha256 des 200 probabilités produites sur les
payloads que je t'ai livrés. **Elle tient même quand MLflow re-sérialise le modèle en
skops** — les octets changent, la réponse non. Deux artefacts qui répondent à l'identique
sur 200 entrées connues sont le même modèle.

Outil livré : `src/evaluation/champion_fingerprint.py`. Dès que ta version existe :

```bash
python src/evaluation/champion_fingerprint.py --check models:/FinTech-Fraud-Xgboost-Candidate/<ta_version>
```

Code retour **0** si c'est le champion, **1** sinon — scriptable en CI. Je l'ai vérifié
dans les deux sens : il valide le champion chargé depuis le registre, et il **rejette**
l'artefact de novembre. Tu n'as donc plus besoin de me faire confiance sur un numéro.

> **Une question qui conditionne ta renumérotation.** Tu pars du principe que les numéros
> repartiront de zéro. C'est vrai **si on rejoue les scripts de journalisation** contre ton
> serveur. Mais le store local est désormais autonome : si tu préfères **copier
> `mlflow.db` et `mlruns/` ensemble**, les `run_id` et les numéros de version sont
> **conservés** — et la v2 reste la v2. Les deux marchent ; dis-moi laquelle tu veux, parce
> que le choix change ce que je t'envoie ensuite.

Pour mémoire, l'état local actuel :

| Rôle | Modèle | Version locale | Artefact |
|---|---|---|---|
| Champion | `FinTech-Fraud-Xgboost-Candidate` | 2 | `fraud_xgboost_equal_budget_sigmoid_calibrated.joblib` |
| Challenger | `FinTech-Fraud-Random-Forest-Candidate` | 2 | `fraud_random_forest_equal_budget_sigmoid_calibrated.joblib` |

Il reste **une décision qui t'appartient** : 20 runs supprimés « en douceur » occupent
encore la base et le stockage. Dis-moi si tu veux un `mlflow gc` avant la copie — je ne
l'ai pas lancé de moi-même sur des données que tu voudrais peut-être inspecter.

## 6. Tes interdits — tous respectés

- **Aucun secret, jeton, dataset, `.joblib` ni `.db` dans Git.** `.gitignore` exclut
  `mlflow.db`, `mlflow.db-shm`, `mlflow.db-wal`, `mlruns/`, `mlartifacts/`, `datasets/`,
  `models/*.joblib` et `.venv/`. Dépôt : 6,4 Mo.
- **Aucun alias `production`**, et aucun stage positionné. L'alias dit *candidate* et il
  le restera tant que l'évaluation finale indépendante n'a pas tourné et qu'aucun seuil
  métier n'est validé avec l'équipe risque. Merci de le noter dans ton rapport comme tu le
  proposes.
- **`register_candidate_models.py` : supprimé**, pas seulement désactivé. Il était derrière
  un garde `--force`, ce qui est un ralentisseur, pas une serrure. Lancé contre le serveur
  partagé il aurait publié les artefacts de novembre. L'historique Git le conserve si
  quelqu'un veut voir comment les versions de novembre ont été produites. Le script à
  utiliser est `register_champion_candidate.py`.

## 7. Dataset dans le README — fait

Nouvelle section **« Obtain the dataset »** : la source Kaggle (`mlg-ulb/creditcardfraud`,
ULB Machine Learning Group), la licence **Database Contents License (DbCL) v1.0**, la
commande `kaggle datasets download`, la citation demandée par les auteurs (Dal Pozzolo et
al., IEEE SSCI 2015), et un contrôle d'intégrité en une ligne avec la forme attendue —
**284 807 × 31, 492 lignes de fraude (0,173 %)** — que j'ai vérifiée contre la copie locale
plutôt que de la citer de mémoire.

La licence est celle publiée sur la data card Kaggle. Kaggle ne sert cette page qu'à un
navigateur, je n'ai donc pas pu la relire automatiquement : un coup d'œil de ta part avant
toute rediffusion ne serait pas du luxe. Ce qu'elle implique ici est simple, et c'est déjà
notre pratique : **le fichier reste hors de Git, on ne le rediffuse pas, on cite la
source.**

---

## Ce que j'attends encore de toi

- **`MLFLOW_TRACKING_URI`** et les identifiants quand le serveur est prêt ;
- ta décision sur le **`mlflow gc`** ;
- la **latence remesurée dans la plateforme**, avant qu'un SLO ne soit écrit nulle part ;
- ton choix entre **registre MLflow** et **artefact joblib** pour l'image d'inférence, que
  je sache quoi te préparer.

Et un rappel qui surprend toujours : **la migration tourne depuis mon dossier de travail,
pas depuis un clone neuf.** Quatre scripts ont besoin de `datasets/creditcard.csv`, de
`calibrated_oof_predictions.csv.gz` et des `models/*.joblib`, tous volontairement hors de
Git. Un clone a le code et les rapports, pas ces entrées.

Merci,
Alaa
