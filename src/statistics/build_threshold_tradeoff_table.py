"""Create readable threshold/review trade-off and Pareto tables from OOF CV results."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "reports/threshold_analysis/threshold_review_tradeoffs_summary.csv"
OUT = ROOT / "reports/threshold_analysis"
OBJECTIVES = [
    "missed_frauds_mean",
    "false_auto_flags_per_100k",
    "legitimate_reviews_mean",
]


def pareto_mask(values: np.ndarray) -> np.ndarray:
    keep = np.ones(len(values), dtype=bool)
    for i, point in enumerate(values):
        dominates = np.all(values <= point, axis=1) & np.any(values < point, axis=1)
        dominates[i] = False
        if dominates.any():
            keep[i] = False
    return keep


def main() -> None:
    frame = pd.read_csv(SOURCE)
    frame["review_capacity_pct"] = (frame.review_capacity_requested * 100).round().astype(int)
    frame["auto_threshold"] = frame.threshold
    frame["missed_frauds_mean"] = frame.missed_frauds_approved_mean
    frame["false_auto_flags_per_100k"] = frame.false_auto_flags_per_100k_mean
    frame["review_queue_mean"] = frame.reviewed_transactions_mean
    frame["legitimate_reviews_mean"] = frame.legitimate_transactions_in_review_mean
    frame["fraud_capture_recall_mean"] = frame.fraud_capture_recall_including_review_mean
    columns = [
        "model", "review_capacity_pct", "auto_threshold",
        "fraud_capture_recall_mean", "missed_frauds_mean",
        "false_auto_flags_per_100k", "review_queue_mean", "legitimate_reviews_mean",
        "frauds_in_review_mean", "auto_flag_precision_mean",
    ]
    grid = frame[columns].sort_values(["model", "review_capacity_pct", "auto_threshold"])
    grid_path = OUT / "threshold_policy_tradeoff_grid.csv"
    grid.to_csv(grid_path, index=False)

    fronts = []
    for _, group in grid.groupby(["model", "review_capacity_pct"], sort=True):
        mask = pareto_mask(group[OBJECTIVES].to_numpy(float))
        fronts.append(group.loc[mask])
    frontier = pd.concat(fronts, ignore_index=True).sort_values(["model", "review_capacity_pct", "missed_frauds_mean"])
    frontier_path = OUT / "threshold_policy_pareto_front.csv"
    frontier.to_csv(frontier_path, index=False)

    targets = []
    for (model, capacity), group in grid.groupby(["model", "review_capacity_pct"], sort=True):
        for target in (0.90, 0.95, 0.99):
            row = group.iloc[(group.fraud_capture_recall_mean - target).abs().argmin()].copy()
            row["illustrative_capture_target"] = target
            row["absolute_target_gap"] = abs(float(row.fraud_capture_recall_mean) - target)
            targets.append(row)
    target_df = pd.DataFrame(targets).sort_values(["illustrative_capture_target", "model", "review_capacity_pct"])
    target_path = OUT / "threshold_policy_recall_target_scenarios.csv"
    target_df.to_csv(target_path, index=False)

    target95 = target_df[target_df.illustrative_capture_target == 0.95]
    lines = [
        "# Tableau de compromis des seuils et de la revue",
        "",
        "## Comment lire ce tableau",
        "",
        "Chaque ligne correspond à un seuil de probabilité et à une capacité de revue. Le modèle envoie à la revue les transactions les plus incertaines selon le score de désaccord déjà calculé; il applique ensuite le seuil aux autres. Une fraude envoyée en revue est comptée comme potentiellement détectée, donc la capture affichée est une simulation idéale de la revue humaine.",
        "",
        "La capture, les fraudes manquées, les fausses alertes automatiques et le nombre de dossiers en revue sont des moyennes des plis CV répétés (5 plis × 3 répétitions). Ce ne sont pas des comptes garantis sur une future période réelle. Aucun seuil ni capacité n’est recommandé ou fixé.",
        "",
        f"La grille complète contient {len(grid):,} seuils/scénarios. La frontière de Pareto conserve les choix non dominés quand on cherche simultanément à réduire les fraudes manquées, les fausses alertes automatiques et les revues de transactions légitimes; elle contient {len(frontier):,} lignes.",
        "",
        "## Exemples proches d’une capture simulée de 95 %",
        "",
        "Ces exemples illustrent le coût associé à une cible de capture; la cible de 95 % est un repère de lecture, pas une exigence métier. Pour chaque modèle/capacité, la ligne sélectionnée est celle dont la moyenne de capture est la plus proche de 95 %.",
        "",
        "| Modèle | Revue max simulée | Seuil | Capture moyenne | Fraudes manquées | Fausses alertes auto / 100k | Dossiers en revue | Revues légitimes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in target95.iterrows():
        lines.append(
            f"| {r.model} | {int(r.review_capacity_pct)}% | {r.auto_threshold:.6g} | {r.fraud_capture_recall_mean:.3%} | "
            f"{r.missed_frauds_mean:.1f} | {r.false_auto_flags_per_100k:.1f} | {r.review_queue_mean:.0f} | {r.legitimate_reviews_mean:.0f} |"
        )
    lines.extend([
        "",
        "## Fichiers détaillés",
        "",
        "- `threshold_policy_tradeoff_grid.csv` : toutes les combinaisons observées de seuil, modèle et capacité.",
        "- `threshold_policy_pareto_front.csv` : choix non dominés selon fraudes manquées, fausses alertes et volume de revues légitimes.",
        "- `threshold_policy_recall_target_scenarios.csv` : lignes les plus proches de 90 %, 95 % et 99 % de capture simulée pour chaque modèle/capacité.",
        "",
        "## Limites",
        "",
        "- La capacité de revue est un pourcentage de transactions du pli, pas une capacité opérationnelle validée.",
        "- Les cas en revue sont supposés détectés pour calculer une borne idéale; le taux de détection humain réel est inconnu.",
        "- Le choix des seuils s’appuie sur des prédictions hors pli issues du même jeu d’entraînement et sur des modèles déjà explorés; ces tableaux servent à comparer les compromis, pas à annoncer une performance finale.",
        "- Le jeu de référence a déjà été consulté dans des diagnostics antérieurs; une évaluation finale indépendante reste nécessaire.",
    ])
    report_path = OUT / "threshold_policy_tradeoff_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {grid_path} ({len(grid)} rows)")
    print(f"Wrote {frontier_path} ({len(frontier)} Pareto rows)")
    print(f"Wrote {target_path} ({len(target_df)} target scenarios)")
    print(f"Wrote {report_path}")
    print("\nNearest illustrative 95% capture points:")
    print(target95[["model", "review_capacity_pct", "auto_threshold", "fraud_capture_recall_mean", "missed_frauds_mean", "false_auto_flags_per_100k", "review_queue_mean", "legitimate_reviews_mean"]].to_string(index=False))

if __name__ == "__main__":
    main()



