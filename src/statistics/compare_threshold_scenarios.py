"""Compare RF and XGBoost at fixed threshold/review scenarios on shared folds."""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "reports" / "threshold_analysis" / "calibrated_oof_predictions.csv.gz"
OUT = ROOT / "reports" / "threshold_analysis"
THRESHOLD = 0.5
CAPACITIES = (0.0, 0.01, 0.02, 0.05, 0.10)
N_SPLITS = 5
ALPHA = 0.05


def holm(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adj_sorted = np.maximum.accumulate(np.minimum(1.0, (len(p) - np.arange(len(p))) * p[order]))
    adj = np.empty_like(adj_sorted)
    adj[order] = adj_sorted
    return adj.tolist()


def fold_scenario(frame: pd.DataFrame, capacity: float) -> dict:
    y = frame.y_true.to_numpy(dtype=int)
    probability = frame.probability.to_numpy(dtype=float)
    uncertainty = frame.uncertainty.to_numpy(dtype=float)
    n = len(y)
    n_review = int(np.ceil(capacity * n)) if capacity else 0
    review_mask = np.zeros(n, dtype=bool)
    if n_review:
        review_mask[np.argsort(-uncertainty, kind="stable")[:n_review]] = True
    auto = (probability >= THRESHOLD) & ~review_mask
    positive = y == 1
    negative = ~positive
    tp = int(np.sum(auto & positive))
    fp = int(np.sum(auto & negative))
    review_tp = int(np.sum(review_mask & positive))
    missed = int(np.sum(~auto & ~review_mask & positive))
    total_pos = int(positive.sum())
    return {
        "review_capacity": capacity,
        "review_rate": float(review_mask.mean()),
        "review_count": int(review_mask.sum()),
        "frauds_in_review": review_tp,
        "legitimate_in_review": int(np.sum(review_mask & negative)),
        "auto_true_positives": tp,
        "missed_frauds": missed,
        "fraud_recall_including_review": float((tp + review_tp) / max(1, total_pos)),
        "false_auto_flags": fp,
        "false_auto_flags_per_100k": float(fp / n * 100000),
        "auto_flag_precision": float(tp / (tp + fp)) if tp + fp else np.nan,
        "fold_transactions": n,
        "fold_frauds": total_pos,
    }


def corrected_test(differences: np.ndarray, n_splits: int) -> dict:
    n = len(differences)
    mean = float(differences.mean())
    sd = float(differences.std(ddof=1))
    correction = 1 / n + 1 / (n_splits - 1)
    se = float(np.sqrt(correction * sd**2))
    df = n - 1
    t_stat = mean / se if se else 0.0
    p_value = float(2 * student_t.sf(abs(t_stat), df)) if se else 1.0
    # Family-wise 95% interval for five review-capacity scenarios.
    ci_critical = float(student_t.ppf(1 - ALPHA / (2 * len(CAPACITIES)), df))
    return {
        "n_paired_folds": n,
        "mean_difference_xgb_minus_rf": mean,
        "sd_paired_difference": sd,
        "corrected_se": se,
        "t_statistic": float(t_stat),
        "degrees_of_freedom": df,
        "p_value": p_value,
        "cohens_dz_descriptive": float(mean / sd) if sd else 0.0,
        "ci95_bonferroni_low": mean - ci_critical * se,
        "ci95_bonferroni_high": mean + ci_critical * se,
    }


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)
    oof = pd.read_csv(INPUT)
    rows = []
    for (repeat, fold, model), frame in oof.groupby(["repeat", "fold", "model"], sort=True):
        for capacity in CAPACITIES:
            rows.append({
                "repeat": int(repeat), "fold": int(fold), "model": model,
                **fold_scenario(frame, capacity),
            })
    per_fold = pd.DataFrame(rows)
    per_fold_path = OUT / "threshold_scenario_fold_metrics.csv"
    per_fold.to_csv(per_fold_path, index=False)

    comparison_rows = []
    for metric in ("missed_frauds", "false_auto_flags_per_100k"):
        p_values = []
        metrics_for_family = []
        for capacity in CAPACITIES:
            pair = per_fold.loc[per_fold.review_capacity == capacity].pivot(
                index=["repeat", "fold"], columns="model", values=metric
            )
            if set(pair.columns) != {"random_forest", "xgboost"}:
                raise ValueError("RF and XGBoost do not have matching paired folds")
            difference = (pair.xgboost - pair.random_forest).to_numpy(dtype=float)
            result = corrected_test(difference, N_SPLITS)
            result.update({"metric": metric, "review_capacity": capacity})
            metrics_for_family.append(result)
            p_values.append(result["p_value"])
        for result, p_adjusted in zip(metrics_for_family, holm(p_values)):
            result["p_holm_within_metric_family"] = p_adjusted
            result["reject_holm_0_05"] = bool(p_adjusted < ALPHA)
            comparison_rows.append(result)

    comparisons = pd.DataFrame(comparison_rows)
    comparisons_path = OUT / "threshold_scenario_statistical_tests.csv"
    comparisons.to_csv(comparisons_path, index=False)

    summary = per_fold.groupby(["model", "review_capacity"], as_index=False).agg(
        missed_frauds_mean=("missed_frauds", "mean"),
        missed_frauds_std=("missed_frauds", "std"),
        recall_mean=("fraud_recall_including_review", "mean"),
        recall_std=("fraud_recall_including_review", "std"),
        false_auto_flags_per_100k_mean=("false_auto_flags_per_100k", "mean"),
        false_auto_flags_per_100k_std=("false_auto_flags_per_100k", "std"),
        review_count_mean=("review_count", "mean"),
        legitimate_in_review_mean=("legitimate_in_review", "mean"),
    )
    report = [
        "# Comparaison statistique RF–XGBoost pour les scénarios de revue",
        "",
        "## Méthode",
        "",
        "Pour chacun des 15 plis appariés (5 plis × 3 répétitions), les deux modèles reçoivent exactement les mêmes lignes. Le seuil de probabilité est fixé à 0,5 pour cette analyse descriptive; on varie la capacité de revue (0/1/2/5/10 %) et on route les scores d’incertitude les plus élevés vers la revue.",
        "",
        "Les différences XGBoost − RF sont testées avec le t-test corrigé pour CV répétée de Nadeau–Bengio (facteur 1/15 + 1/4, ddl=14). Holm est appliqué aux cinq scénarios pour chaque résultat. Les intervalles à 95 % sont Bonferroni simultanés sur ces cinq scénarios. Cohen dz est descriptif; la différence moyenne est l’effet directement interprétable.",
        "",
        "## Fraudes manquées — résultat principal",
        "",
        "Une différence négative signifie moins de fraudes manquées avec XGBoost.",
        "",
        "| Revue | FN RF moyen ± écart-type | FN XGBoost moyen ± écart-type | Différence XGB−RF | IC Bonferroni 95 % | Holm p | Significatif ? |",
        "|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for capacity in CAPACITIES:
        rf = summary[(summary.model == "random_forest") & (summary.review_capacity == capacity)].iloc[0]
        xgb = summary[(summary.model == "xgboost") & (summary.review_capacity == capacity)].iloc[0]
        stat = comparisons[(comparisons.metric == "missed_frauds") & (comparisons.review_capacity == capacity)].iloc[0]
        report.append(
            f"| {capacity:.0%} | {rf.missed_frauds_mean:.1f} ± {rf.missed_frauds_std:.1f} | "
            f"{xgb.missed_frauds_mean:.1f} ± {xgb.missed_frauds_std:.1f} | "
            f"{stat.mean_difference_xgb_minus_rf:+.1f} | [{stat.ci95_bonferroni_low:+.1f}, {stat.ci95_bonferroni_high:+.1f}] | "
            f"{stat.p_holm_within_metric_family:.4g} | {'Oui' if stat.reject_holm_0_05 else 'Non'} |"
        )
    report.extend([
        "",
        "## Interprétation",
        "",
        "Les écarts de FN observés sont modestes par rapport à leur variation entre répétitions; les comparaisons corrigées diront s’ils sont statistiquement concluants dans ce protocole. Si aucun scénario n’est significatif après Holm, on garde RF et XGBoost comme candidats sans prétendre qu’un est supérieur sur ce résultat.",
        "",
        "Le tableau des fausses alertes automatiques, traité comme résultat secondaire, et les tailles d’effet sont dans `threshold_scenario_statistical_tests.csv`. Les métriques sont aussi exportées par pli dans `threshold_scenario_fold_metrics.csv`.",
        "",
        "## Limites",
        "",
        "- Les capacités de revue sont des scénarios, pas des limites opérationnelles approuvées.",
        "- Tous les cas frauduleux envoyés en revue sont comptés comme détectés pour cette simulation; ce n’est pas une mesure de performance humaine.",
        "- Les hyperparamètres et seuils ont été explorés sur la même partition d’entraînement; ces résultats sont descriptifs, pas une évaluation finale indépendante.",
        "- Le holdout de référence a déjà été consulté dans des diagnostics précédents.",
        "",
    ])
    report_path = OUT / "threshold_scenario_statistical_analysis.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {per_fold_path}")
    print(f"Wrote {comparisons_path}")
    print(f"Wrote {report_path}")
    print(comparisons[comparisons.metric == "missed_frauds"][
        ["review_capacity", "mean_difference_xgb_minus_rf", "p_value", "p_holm_within_metric_family", "ci95_bonferroni_low", "ci95_bonferroni_high", "reject_holm_0_05"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
