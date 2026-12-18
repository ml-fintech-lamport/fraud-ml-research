# Note de décision provisoire — candidats de détection de fraude

## But

Préparer la comparaison des candidats selon l’objectif exprimé par l’équipe ML : **manquer le moins de fraudes possible tout en maîtrisant les fausses alertes et la charge de revue humaine**. Cette note ne choisit pas de champion et ne définit aucune règle de production.

## Ce que les résultats actuels disent

### Benchmark de classement des cinq modèles

La moyenne de PR-AUC la plus haute du benchmark initial est celle de Random Forest (0,8210), suivie de XGBoost (0,8144). La différence RF–XGBoost n’est pas statistiquement concluante après correction dans le test pairwise corrigé (différence PR-AUC moyenne +0,0067; p Holm=1,00; IC corrigé incluant zéro). Il s’agit des configurations initiales du benchmark; elles ne représentent pas une comparaison finale de configurations optimisées au même budget.

Ce score de classement ne répond pas à lui seul à la question opérationnelle : combien de fraudes manque-t-on, combien de transactions légitimes bloque-t-on ou envoie-t-on en revue ? Voir `five_model_benchmark_shortlist.csv` et `reports/statistics/benchmark_statistical_analysis.md`.

### Scénarios opérationnels à seuil 0,5

Sur la partition d’entraînement en prédictions hors pli, moyennées sur les trois répétitions :

- **Sans revue** : RF manque 111.0 fraudes en moyenne; XGBoost en manque 70.3. XGBoost a donc moins de FN dans ce scénario, mais 7.9 fausses alertes automatiques de plus pour 100 000 transactions.
- **Avec 1 % de revue simulée** : la file représente environ 2270 transactions sur les 226 980 lignes; RF manque 49.3 fraudes et XGBoost 46.0. Une analyse corrigée séparée, qui applique le classement d’incertitude à l’intérieur de chaque pli, ne trouve pas de différence concluante. Cette analyse par pli n’est toutefois pas exactement le même calcul que la table agrégée par répétition ci-dessus; on ne lui attribue donc pas une p-value comme si elle testait directement ces comptes agrégés.
- **Avec 5 % de revue simulée** : la file représente environ 11349 transactions; RF manque 44.0 fraudes et XGBoost 45.0. Les valeurs ci-dessus sont descriptives. Le test corrigé par pli, avec revue classée séparément dans chaque pli, ne trouve pas de différence concluante, mais sa méthode de routage n’est pas strictement identique à l’agrégation par répétition utilisée pour ces exemples.

Le calcul suppose qu’une fraude envoyée en revue sera potentiellement détectée. C’est une borne optimiste de simulation, pas une mesure des performances d’un analyste humain. Les taux de revue sont des scénarios, pas des limites d’équipe approuvées. Les résultats détaillés sont dans `rf_xgboost_operating_points_threshold_0_5.csv` et `reports/threshold_analysis/threshold_scenario_statistical_analysis.md`.

> ⚠️ **Périmé (18 décembre).** Ces scénarios de revue ont été calculés avec les
> configurations de novembre, pas avec le champion à budget égal, et la file de revue y
> est triée par le score de désaccord. L'analyse courante, sur les prédictions hors pli
> du champion et avec routage conforme, est dans
> `reports/uncertainty/conformal_review_routing_findings.md`.

### Repère proche de 95 % de capture simulée

Le tableau existant montre qu’approcher 95 % de capture nécessite un seuil de probabilité extrêmement bas et produit environ 49 000 à 55 000 fausses alertes automatiques pour 100 000 transactions selon le modèle/scénario. Cela montre pourquoi « maximiser le rappel » sans plafond de fausses alertes et de revue ne définit pas une politique exploitable. Le 95 % est un repère de lecture seulement, pas un objectif adopté.

### Précision sur les deux calculs de revue

`threshold_review_tradeoffs_summary.csv` classe l’incertitude sur les lignes hors pli réunies dans chaque répétition. L’analyse corrigée de `threshold_scenario_statistical_analysis.md` calcule au contraire la capacité de revue séparément dans chaque pli, puis compare les résultats appariés de ces plis. Ces procédures peuvent produire des nombres ou même une direction d’écart différents, notamment à 5 % de revue. Les résultats statistiques par pli restent une sensibilité complémentaire; ils ne doivent pas être présentés comme le test direct des totaux agrégés dans le tableau de politique. Pour une conclusion statistique sur une politique précise, il faudra figer cette même règle de routage et l’évaluer sur des prédictions indépendantes appropriées.

## Shortlist, sans gagnant

- **XGBoost** reste un candidat à examiner en priorité si la contrainte principale est de réduire les fraudes manquées, notamment sans revue ou avec une revue limitée. Son coût en fausses alertes doit être explicitement accepté et vérifié.
- **Random Forest** reste un comparateur important : il a la plus haute PR-AUC moyenne du benchmark initial et une précision supérieure au point de fonctionnement initial, mais un rappel inférieur à XGBoost dans ce benchmark.
- **Aucun modèle n’est déclaré champion.** Avec une capacité de revue d’au moins 1 % à seuil 0,5, les différences RF/XGBoost en FN ne sont pas concluantes. Les résultats proviennent de la même partition d’entraînement explorée et les seuils ont été étudiés sur ces prédictions.

## Informations à obtenir avant toute sélection opérationnelle

Le service de risque/backend doit préciser, si possible :

1. le maximum de transactions ou de pourcentage que l’équipe peut envoyer en revue par jour;
2. la tolérance aux faux positifs (par période ou pour 100 000 transactions);
3. si le blocage automatique doit être réservé aux cas les plus certains et comment traiter les cas incertains;
4. les coûts relatifs d’une fraude manquée, d’une fausse alerte et d’une revue humaine.

Sans ces limites, on peut présenter une frontière de Pareto et des scénarios, mais pas sélectionner un point unique ni prétendre qu’il est le « meilleur » pour l’entreprise.

## Statut de validation

- Capacités 0/1/2/5/10 % et seuils : exploratoires, non approuvés.
- Versions RF/XGBoost du registre local : candidates provisoires sans alias de production.
- Le jeu de référence a déjà servi à des diagnostics; il ne constitue pas un test final indépendant.
- La sélection du modèle et de la règle doit être faite sur validation, puis évaluée une seule fois sur un jeu réellement indépendant.
