# Protocole à préparer pour l’évaluation finale indépendante

> Ce document décrit **la marche à suivre**. Pour ce que l'absence de cette évaluation
> implique aujourd'hui — ce que les chiffres du dossier sont, pourquoi la partition de
> test de référence ne peut plus en tenir lieu, et quelles affirmations sont ou ne sont
> pas soutenables — voir `independent_evaluation_limitation.md`.

## Pourquoi cette étape est nécessaire

La validation croisée répétée et les scénarios actuels sont utiles pour comparer des candidats. Le jeu de référence a toutefois déjà servi à des diagnostics; les résultats du projet ne peuvent donc pas être présentés comme une performance finale mesurée sur un jeu resté intact.

## Données requises

Obtenir un jeu de transactions réservé à l’évaluation finale, avec la même définition de variables (`V1`–`V28`, `Amount`) et les étiquettes `Class` disponibles uniquement pour calculer les métriques hors ligne. Il doit être isolé du développement et ne pas recouvrir les données d’entraînement/validation; enregistrer sa provenance, période, nombre de lignes, nombre de fraudes et empreinte cryptographique. Si une source temporelle est disponible, privilégier une période postérieure et documenter le décalage de distribution.

Ne pas réutiliser comme « indépendant » le holdout déjà consulté. Si aucune donnée neuve n’est disponible, le rapport final doit déclarer cette limite et les résultats actuels doivent rester CV/exploratoires.

## Verrouillage avant ouverture du jeu final

Avant de consulter les étiquettes finales, consigner dans MLflow et dans le rapport :

- nom, version et hash de l’artefact candidat;
- prétraitement/calibration inclus dans le pipeline;
- modèle et version des dépendances;
- seuil de probabilité et règle de routage vers la revue;
- limites d’acceptation décidées avec le responsable risque/backend (FN/recall, fausses alertes, capacité humaine);
- métrique primaire et métriques secondaires;
- protocole d’intervalle de confiance;
- date et responsable de la validation.

Toute modification du modèle, du seuil ou de la règle après consultation de ce jeu invalide son rôle de test final; il devient alors une donnée de développement et il faut un nouvel ensemble indépendant.

## Évaluation à rapporter

Au minimum, rapporter :

- matrice de confusion avec TP, FP, FN, TN;
- nombre et taux de fraudes manquées (FN) et rappel;
- précision, F1, MCC et PR-AUC / Average Precision;
- nombre de fausses alertes automatiques par 100 000 transactions;
- nombre de dossiers orientés vers la revue, part légitime et fraudes en revue;
- calibration (Brier score, courbe de fiabilité et ECE avec définition documentée);
- latence d’inférence par requête, séparée de la latence réseau;
- intervalles de confiance, méthode et hypothèses;
- résultats par sous-période ou segment si les données le permettent, avec précaution sur les petits effectifs.

La capture incluant les fraudes envoyées en revue doit être présentée comme une borne simulée, sauf si le taux réel de détection humaine a lui-même été mesuré.

## Ordre d’exécution

1. DevOps fournit le stockage sécurisé de l’évaluation et/ou la référence du nouveau jeu, sans l’exposer au développement.
2. L’équipe risque/backend confirme les plafonds de faux positifs et de revue. S’ils ne sont pas disponibles, le rapport indique qu’aucune politique métier n’est validée.
3. Sur les données de validation seulement, sélectionner le candidat et le point de fonctionnement selon les critères convenus.
4. Verrouiller le modèle, le seuil et la règle; logguer ces identifiants dans MLflow.
5. Exécuter une fois l’évaluateur sur le jeu final; enregistrer métriques, intervalles, matrice de confusion, rapport, hash des données et hash modèle dans MLflow.
6. Comparer les résultats aux critères d’acceptation. Une promotion nécessite une approbation explicite; sinon conserver le statut candidat.

## Rôle du suivi MLflow local à cette étape

Jusqu’à l’arrivée du serveur partagé, journaliser localement le protocole et les décisions. Le tracking local ne transforme pas un jeu exploré en test indépendant et ne vaut pas promotion. Après mise à disposition du serveur partagé, recopier le run et ses artefacts vers l’URI commun.
