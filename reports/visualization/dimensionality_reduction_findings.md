# Projections PCA / t-SNE / UMAP — structure des données et comportement du modèle

Tâche 7 du sujet : *« Use PCA, t-SNE and/or UMAP to visualize financial data, clusters,
outliers, class separation, errors and model behavior. »*

Script : `src/visualization/project_feature_space.py`
Figures : `projection_class_separation.png`, `projection_model_errors.png`,
`projection_risk_score.png`
Données : `projection_coordinates.csv.gz`, `projection_metadata.json`,
`neighbourhood_purity.json`

---

## 1. Une réserve à énoncer avant toute figure

`V1`–`V28` **sont déjà des composantes principales** des variables d'origine, non
divulguées pour raison de confidentialité. Faire une ACP ici, c'est donc faire **une ACP
d'une ACP** : on cherche les directions de variance maximale *à l'intérieur d'un espace
déjà pivoté*. C'est un résumé en deux dimensions parfaitement légitime, mais ce n'est pas
« réduire des données financières brutes », et la figure ne doit pas être légendée comme
si c'en était une.

Les deux premières composantes ne portent que **22,9 % de la variance** (CP1 16,9 %,
CP2 5,9 %) — conséquence directe du fait que l'espace d'entrée est déjà décorrélé. Une
séparation faible à l'écran n'indique donc pas qu'un modèle ne peut pas classer : il
travaille dans 29 dimensions, pas dans 2.

## 2. Méthode

Échantillon de projection : **les 378 fraudes** de la partition d'entraînement plus
**20 000 transactions légitimes** tirées au hasard — t-SNE et UMAP ne passent pas à
l'échelle sur 283 726 lignes.

> **La densité visuelle n'est pas la prévalence.** Les figures montrent environ 1 fraude
> pour 50 légitimes, contre 1 pour 580 dans la réalité. Aucun taux ne peut être lu sur
> ces images.

**La coloration des erreurs vient des prédictions hors pli** (moyenne des trois
répétitions, champion XGBoost calibré, seuil 0,5). Chaque point est colorié selon la
façon dont le modèle l'a traité *alors qu'il ne faisait pas partie de son pli
d'entraînement*. Colorier avec des prédictions en échantillon aurait dessiné l'erreur
d'apprentissage, c'est-à-dire la mémoire du modèle et non son comportement.

| Issue hors pli | n |
|---|---:|
| Vrai négatif | 19 988 |
| Fraude détectée | 309 |
| Fraude manquée | 69 |
| Fausse alerte | 12 |

## 3. Ce que montrent les figures

**Séparation des classes.** En ACP, les fraudes se détachent nettement vers la gauche de
CP1, tandis que la masse légitime forme une bande verticale compacte. En t-SNE et UMAP,
un **amas de fraudes dense et isolé** apparaît, mais d'autres fraudes sont dispersées
dans le nuage légitime. La structure n'est donc pas « deux groupes » : c'est **un noyau
de fraude compact plus une population dispersée**.

**Clusters et valeurs aberrantes.** t-SNE et UMAP découpent les transactions légitimes en
nombreux sous-groupes, ce qui est attendu d'un trafic hétérogène. En ACP, 53 points
extrêmes sortent du cadre : ce sont des transactions à valeurs très atypiques, en
majorité légitimes.

**Comportement du modèle — le résultat principal.** Les fraudes détectées (bleu) se
concentrent dans l'amas compact. Les fraudes manquées (croix orange) sont **dispersées
une à une à l'intérieur du nuage légitime**. Les deux populations n'occupent pas le même
territoire.

## 4. Mesure de cette impression visuelle

Une figure suggère ; elle ne prouve pas. Pour chaque transaction, on compte la part de
ses **20 plus proches voisins** qui sont des fraudes, dans l'espace standardisé à 29
dimensions, **mesurée contre les 283 726 lignes complètes** (et non contre
l'échantillon réduit, ce qui gonflerait les pourcentages) :

| Groupe | n | Voisins fraude | Enrichissement vs hasard | Sans **aucun** voisin fraude |
|---|---:|---:|---:|---:|
| **Fraude détectée** | 309 | **83,9 %** | ×502 | 2 / 309 (0,6 %) |
| **Fraude manquée** | 69 | **5,6 %** | ×34 | **47 / 69 (68,1 %)** |
| Fausse alerte | 12 | 53,3 % | ×319 | 1 / 12 |
| Vrai négatif | 19 988 | 0,0 % | ×0,2 | 19 912 / 19 988 |

Prévalence de base : **0,167 %**.
Mann–Whitney (détectées > manquées) : **U = 21 003, p = 1,6 × 10⁻³⁷**.

**Les fraudes détectées vivent dans un voisinage à 84 % frauduleux ; les fraudes
manquées dans un voisinage à 5,6 %, et plus des deux tiers d'entre elles n'ont
strictement aucune fraude parmi leurs 20 plus proches voisins.** L'écart est d'un
facteur 15.

## 5. Ce que cela explique

Une seule propriété géométrique rend compte des erreurs **dans les deux sens** :

> Le modèle classe selon le voisinage. Il se trompe exactement là où le voisinage d'un
> point contredit son étiquette.

- Les **fraudes manquées** sont des fraudes isolées en territoire légitime. Aucun modèle
  travaillant sur cette représentation ne peut les distinguer : rien autour d'elles ne
  les signale. Ce ne sont pas des erreurs de réglage, mais une **limite de la
  représentation**.
- Les **fausses alertes** sont le cas symétrique : 12 transactions légitimes situées
  profondément dans le territoire de fraude (53,3 % de voisins frauduleux, soit 319 fois
  le hasard). Le modèle ne se comporte pas de façon erratique — il lit correctement un
  voisinage qui se trouve être trompeur.

Cela précise aussi la conclusion de `reports/validation/generalization_and_memorization.md`.
Le modèle **prédit** — il transfère à de nouveaux plis, résiste au regroupement par
rafales et s'effondre sous étiquettes permutées. Mais il prédit **en exploitant la
structure locale**, et la part de fraude dépourvue de structure locale lui est
inaccessible. Les ~18 % de fraudes isolées constituent le plafond de performance de cette
représentation, pas un défaut d'entraînement.

**Conséquence pratique :** chercher du gain par un réglage supplémentaire a peu de chances
d'aboutir. Le levier serait de **nouvelles variables** — historique du porteur, vitesse
de transaction, écart au comportement habituel — qui donneraient un contexte aux fraudes
aujourd'hui isolées. C'est une recommandation d'ingénierie des variables, et elle sort du
périmètre du jeu de données fourni.

## 6. Intégration au tableau de bord React

`projection_coordinates.csv.gz` contient une ligne par transaction projetée :

| Colonne | Contenu |
|---|---|
| `source_row_id` | identifiant stable, commun aux autres rapports |
| `y_true` | classe réelle |
| `oof_probability`, `oof_uncertainty` | score hors pli du champion |
| `outcome` | `true_negative` / `fraud_caught` / `fraud_missed` / `false_alert` |
| `pca_x`,`pca_y`, `tsne_x`,`tsne_y`, `umap_x`,`umap_y` | les trois projections |

Le frontend n'a donc rien à recalculer : il affiche des coordonnées et filtre sur
`outcome`. La palette est consignée dans `projection_metadata.json` afin que la vue web et
le rapport écrit forment un seul système visuel. Elle a été validée pour le daltonisme
(trois teintes catégorielles, aucun échec sur toutes les paires), et la classe majoritaire
est tracée en gris récessif — c'est un fond de contexte, pas une série.

**Suggestion d'interaction**, à confirmer avec la personne en charge du frontend : un
survol affichant `oof_probability` et `outcome`, et un filtre sur `outcome` — voir les
69 fraudes manquées seules rend le propos du §5 immédiatement lisible.

## 7. Limites

- **22,9 % de variance seulement** sur les deux premières composantes : l'ACP résume peu.
- En **t-SNE, les distances entre amas et leurs tailles apparentes n'ont aucun sens** ;
  seuls les voisinages locaux en ont. Idem, plus faiblement, pour UMAP.
- t-SNE **n'a pas d'extension hors échantillon** : une nouvelle transaction ne peut pas
  être placée sur ce panneau sans tout recalculer. ACP et UMAP, eux, savent transformer
  de nouveaux points — c'est un critère si le tableau de bord doit afficher du trafic en
  direct.
- Les deux méthodes sont **stochastiques**. La graine est fixée, mais une autre graine
  donnerait une carte d'allure différente de la même structure.
- Les projections sont ajustées sur l'échantillon de visualisation, pas sur le jeu
  complet.
- Les mesures de voisinage du §4 utilisent la distance euclidienne sur variables
  standardisées — le même choix que partout ailleurs dans le dossier, mais c'en est un.
