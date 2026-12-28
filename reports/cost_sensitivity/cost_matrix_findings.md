# Matrice de coûts — le seuil de décision en euros

**Question :** le dossier mesure le point de fonctionnement en *comptes* — fraudes
manquées, fausses alertes, dossiers en revue. Que devient la décision quand on lui attache
un coût ?

**Réponse courte :** le seuil 0,5 n'est optimal sur aucune des quatre partitions testées,
il coûte de 1,8 % à 32 % de trop. Mais le minimum exact de la courbe de coût est **du
bruit d'échantillon** et ne doit pas être déployé. Le seuil à retenir est celui que la
règle de Bayes déduit de la matrice de coûts : il n'est jamais plus de 4,5 % au-dessus du
meilleur atteignable, et il se défend parce qu'il vient de la matrice et non d'un
échantillon.

Script : `src/statistics/analyze_cost_matrix.py`
Données : `cost_threshold_curve.csv`, `cost_optimal_thresholds.csv`,
`cost_matrix_sensitivity.csv`, `cost_matrix_metadata.json`

---

## 1. Pourquoi les comptes ne suffisent pas

Dans la copie de modélisation (après déduplication, 283 726 lignes, 473 fraudes) :

| | Montant des fraudes |
|---|---:|
| Médiane | **9,82 €** |
| Moyenne | 123,87 € |
| Total volé | 58 591 € |
| Fraudes à 0,00 € | 25 |
| Part portée par les 10 % de fraudes les plus chères | **62 %** |

Ces chiffres décrivent le **jeu dédoublonné entier** (473 fraudes). La partition
d'entraînement, sur laquelle portent les prédictions hors pli, en contient 378, dont 18 à
0,00 € — c'est ce second chiffre que rapportent les métadonnées de l'exécution. Les deux
sont justes ; seule leur base diffère.

La PR-AUC traite une fraude à 9 € et une fraude à 2 126 € comme identiques, et une cible
de rappel aussi. **Dix pour cent des fraudes portent près des deux tiers de l'argent.**
C'est l'angle mort que cette analyse comble.

## 2. Protocole

Les prédictions hors pli du champion — `reports/uncertainty/champion_oof_predictions.csv.gz`,
3 répétitions × 5 plis sur les 226 980 lignes de la partition d'entraînement — jointes au
montant de chaque transaction. **Aucun modèle n'est réentraîné**, et pour la partie hors
pli aucun modèle n'est même chargé : seule la position du seuil change.

**La jointure est vérifiée, pas supposée.** `source_row_id` indexe la copie
`raw.drop_duplicates().reset_index(drop=True)`, pas le CSV brut : joindre les montants sur
le fichier brut désaligne silencieusement toutes les lignes situées après le premier
doublon. Le script l'atteste dans les données plutôt que de le promettre —
`join_self_check` exige que le `y_true` porté par chaque prédiction égale le `Class` de la
ligne d'où vient le montant, pour les 680 940 lignes. `passed = true`, 0 ligne non
appariée, 0 étiquette discordante.

### La matrice

Pour une transaction de probabilité `p` et un seuil `t` :

| Issue | Coût |
|---|---|
| Fraude manquée (`p < t`, fraude) | `C_fn` = **le montant de la transaction**, plancher paramétrable |
| Fausse alerte (`p ≥ t`, légitime) | `C_fp` = coût fixe de revue |
| Fraude captée (`p ≥ t`, fraude) | `C_tp` = coût de revue, par défaut égal à `C_fp` |
| Passage correct | 0 |

Le seuil analytique en découle : `t* = C_fp / (C_fp + C_fn − C_tp)`. Avec `C_fp = 3 €` et
un coût moyen de fraude manquée de 115,94 € sur la partition d'entraînement, **`t* =
0,0259`**. Cette règle n'a de sens que parce que les probabilités servies sont calibrées.

## 3. Résultats

`C_fp = C_tp = 3 €`, `C_fn` = montant, plancher 0. Plateau = intervalle de seuils dont le
coût total est à moins de 1 % du minimum.

| Partition | Plateau | Coût au minimum | Coût au seuil de Bayes | Coût au seuil 0,5 | Surcoût du 0,5 |
|---|---|---:|---:|---:|---:|
| hors pli, rép. 1 | 0,0013 – 0,152 | 11 153 € | 11 622 € *(+4,2 %)* | 12 075 € | **+8,3 %** |
| hors pli, rép. 2 | 0,158 – 0,328 | 11 864 € | 12 400 € *(+4,5 %)* | 12 075 € | **+1,8 %** |
| hors pli, rép. 3 | 0,0011 – 0,0070 | 11 205 € | 11 691 € *(+4,3 %)* | 11 827 € | **+5,5 %** |
| holdout de diagnostic | 0,0218 – 0,0269 | 3 067 € | 3 076 € *(+0,3 %)* | 4 056 € | **+32,2 %** |

### 3.1 Le minimum exact est du bruit — c'est le résultat principal

Les plateaux des trois répétitions sont 0,0013–0,152 / 0,158–0,328 / 0,0011–0,0070. Le
recouvrement n'est **ni total ni nul, et il faut le dire précisément** : celui de la
répétition 3 est presque entièrement contenu dans celui de la répétition 1 (elles se
recouvrent sur 0,0013–0,0070), tandis que celui de la répétition 2 est **disjoint des deux
autres** et se situe un ordre de grandeur plus haut. Deux répétitions sur trois désignent
donc la même région de seuils bas ; la troisième est une valeur aberrante. L'une des trois
s'étend sur **deux décades** pour moins de 1 % d'écart de coût. Le minimum se déplace de
0,0012 à 0,33 d'une répétition à l'autre, et le seuil de Bayes tombe dans le plateau de la
répétition 1 mais hors de celui des deux autres.

La raison est mécanique : avec des coûts pondérés par le montant, le total est dominé par
quelques très grosses fraudes. Qu'une fraude à 2 000 € bascule d'un côté ou de l'autre de
la coupe déplace le total plus que le seuil lui-même. **Annoncer « utilisez 0,327693 »
serait un artefact d'échantillon présenté comme une décision.**

### 3.2 Ce qui est stable, en revanche

Deux faits tiennent sur les quatre partitions :

- **Le seuil 0,5 n'est jamais optimal.** Il coûte de +1,8 % à +32,2 %.
- **Le seuil de Bayes n'est jamais loin du meilleur atteignable** : +4,2 %, +4,5 %, +4,3 %
  et +0,3 %.

C'est ce qui le rend défendable. Il ne gagne pas le concours du minimum, il est
*robuste* : il se déduit de la matrice de coûts, pas d'un tirage. Sur le holdout, la
seule partition dont la courbe est bien conditionnée (plateau de 0,09 décade seulement),
il est à **0,3 % de l'optimum** — et c'est là que l'accord entre théorie et mesure est le
plus net.

## 4. Sensibilité au seul paramètre non mesuré

`C_fp` n'est mesuré nulle part dans ce projet. Moyenne sur les trois répétitions hors pli :

| `C_fp` | Seuil de Bayes | Surcoût du seuil 0,5 |
|---:|---:|---:|
| 1 € | 0,0086 | +26,7 % |
| 2 € | 0,0173 | +10,9 % |
| 3 € | 0,0259 | +5,2 % |
| 5 € | 0,0431 | +2,6 % |
| 10 € | 0,0863 | +1,5 % |
| 20 € | 0,1725 | +1,3 % |

Le seuil de Bayes est proportionnel à `C_fp` tant que `C_fp ≪ C_fn`. Plus la revue coûte
cher, moins le seuil 0,5 est pénalisant — ce qui est cohérent : à 20 € la revue, filtrer
large devient coûteux.

*Note de lecture : la colonne « seuil empirique optimal » du CSV de sensibilité ne figure
pas ici. Sa moyenne entre répétitions n'a pas de sens, pour la raison exposée en §3.1.*

## 5. Ce que ce rapport ne dit pas

- **`C_fp` doit venir du responsable risque.** Les 3 € sont une valeur d'illustration, et
  chaque euro affiché en dépend. Le livrable ML est la courbe et la règle, pas le point.
- **`Amount` n'est pas la perte**, c'en est une approximation : ni rétrofacturation, ni
  récupération partielle, ni départ de client.
- **Avec le plancher par défaut à 0, les 25 fraudes à 0,00 € sont gratuites à manquer**,
  ce qui est faux — ce sont typiquement des tests de carte qui précèdent la vraie fraude.
  `--fn-floor` existe pour leur donner un prix.
- **Un scalaire de coût écrase le front de Pareto à trois objectifs** de
  `reports/threshold_analysis/` en un seul nombre, et cache les arbitrages que ce front
  servait à montrer. Les deux vues sont complémentaires.
- **Hors pli sur la partition d'entraînement** : ce sont des scénarios sur cette
  partition, pas des comptes garantis sur une période future. Le holdout, lui, a déjà
  servi à des diagnostics.
- Aucune évaluation finale indépendante n'a eu lieu
  (`reports/evaluation/final_independent_evaluation_protocol.md`).

## 6. Conséquence pratique

Le seuil est exposé par le service comme la variable d'environnement
`ML_PREDICTION_THRESHOLD` (`src/service/app.py`) : le changer est une **modification de
configuration**, sans toucher ni au modèle, ni à l'artefact, ni au registre.

La décision reste celle du métier. Ce rapport lui fournit de quoi la prendre : une
formule, une courbe, et le fait que la valeur actuellement servie est le défaut de
scikit-learn plutôt qu'un choix.
