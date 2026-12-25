"""Analyze paired repeated-CV metrics with a corrected resampled t-test.

The correction approximates dependence from overlapping training sets. The
results are exploratory, not a replacement for an untouched final test set.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "reports" / "benchmarks" / "final" / "benchmark_metrics_long.csv"
OUTPUT_DIR = ROOT / "reports" / "statistics"
PRIMARY_METRIC = "pr_auc_average_precision"
SECONDARY_METRICS = ["roc_auc", "mcc", "f1", "precision", "recall", "accuracy"]
N_SPLITS = 5
N_REPEATS = 3
ALPHA = 0.05


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in original order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted_sorted = np.maximum.accumulate(
        np.minimum(1.0, (len(p) - np.arange(len(p))) * p[order])
    )
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()


def corrected_pairwise(values: pd.DataFrame, metric: str) -> pd.DataFrame:
    wide = values.pivot(index=["repeat", "fold"], columns="model", values="value")
    models = sorted(wide.columns.tolist())
    comparisons: list[dict] = []
    n = len(wide)
    correction = (1.0 / n) + (1.0 / (N_SPLITS - 1))
    df = n - 1
    alpha_ci = ALPHA / max(1, len(list(itertools.combinations(models, 2))))
    critical_ci = float(student_t.ppf(1 - alpha_ci / 2, df))

    for model_a, model_b in itertools.combinations(models, 2):
        differences = (wide[model_a] - wide[model_b]).to_numpy(dtype=float)
        mean_diff = float(differences.mean())
        sd_diff = float(differences.std(ddof=1))
        corrected_se = float(np.sqrt(correction * sd_diff**2))
        if corrected_se == 0:
            t_stat = 0.0 if mean_diff == 0 else float(np.sign(mean_diff) * np.inf)
            p_value = 1.0 if mean_diff == 0 else 0.0
        else:
            t_stat = mean_diff / corrected_se
            p_value = float(2 * student_t.sf(abs(t_stat), df))
        comparisons.append({
            "metric": metric,
            "model_a": model_a,
            "model_b": model_b,
            "n_paired_splits": n,
            "mean_a": float(wide[model_a].mean()),
            "mean_b": float(wide[model_b].mean()),
            "mean_difference_a_minus_b": mean_diff,
            "sd_of_paired_differences": sd_diff,
            "corrected_standard_error": corrected_se,
            "corrected_t": float(t_stat),
            "degrees_of_freedom": df,
            "p_value": p_value,
            "cohens_dz_descriptive": float(mean_diff / sd_diff) if sd_diff else 0.0,
            "ci95_bonferroni_low": mean_diff - critical_ci * corrected_se,
            "ci95_bonferroni_high": mean_diff + critical_ci * corrected_se,
            "holm_family": f"10 pairwise comparisons for {metric}",
        })
    adjusted = holm_adjust([row["p_value"] for row in comparisons])
    for row, p_adj in zip(comparisons, adjusted):
        row["p_holm"] = p_adj
        row["reject_holm_0_05"] = bool(p_adj < ALPHA)
    return pd.DataFrame(comparisons)


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError(f"Benchmark results not found: {INPUT}")
    data = pd.read_csv(INPUT)
    if data.duplicated(["model", "repeat", "fold", "metric"]).any():
        raise ValueError("Duplicate model/repeat/fold/metric rows found")

    primary_models = sorted(data.loc[data.metric == PRIMARY_METRIC, "model"].unique())
    split_sets = {
        model: set(map(tuple, data.loc[(data.model == model) & (data.metric == PRIMARY_METRIC), ["repeat", "fold"]].to_numpy()))
        for model in primary_models
    }
    if len({frozenset(s) for s in split_sets.values()}) != 1:
        raise ValueError("Models do not share identical repeated-CV splits")
    if len(next(iter(split_sets.values()))) != N_SPLITS * N_REPEATS:
        raise ValueError("Unexpected number of repeated-CV splits")

    result_frames = []
    for metric in [PRIMARY_METRIC, *SECONDARY_METRICS]:
        subset = data.loc[data.metric == metric, ["model", "repeat", "fold", "value"]]
        result_frames.append(corrected_pairwise(subset, metric))
    comparisons = pd.concat(result_frames, ignore_index=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "benchmark_pairwise_tests.csv"
    comparisons.to_csv(csv_path, index=False)

    means = (
        data.loc[data.metric.isin([PRIMARY_METRIC, "roc_auc", "mcc", "precision", "recall", "f1"])]
        .groupby(["model", "metric"], as_index=False)["value"].mean()
    )
    primary = means.loc[means.metric == PRIMARY_METRIC].sort_values("value", ascending=False)
    primary_tests = comparisons.loc[comparisons.metric == PRIMARY_METRIC].sort_values("p_holm")
    report = [
        "# Analyse statistique du benchmark répété",
        "",
        "## Protocole",
        "",
        f"- Métrique primaire : `{PRIMARY_METRIC}` (Average Precision / PR-AUC), choisie car la fraude est très minoritaire.",
        f"- Comparaisons appariées sur les mêmes {N_SPLITS} plis × {N_REPEATS} répétitions ({N_SPLITS * N_REPEATS} différences par paire).",
        "- Test pairwise : t-test corrigé pour CV répétée (variance corrigée de Nadeau–Bengio), avec facteur `1/n + n_test/n_train = 1/15 + 1/4` et 14 degrés de liberté.",
        "- Correction de Holm sur les 10 paires de modèles pour chaque métrique; les métriques secondaires restent exploratoires.",
        "- IC simultanés à 95 % conservateurs par Bonferroni sur les 10 paires. `Cohen dz` est donné comme taille d’effet descriptive non corrigée; la différence moyenne en points de métrique est l’effet le plus interprétable.",
        "- Analyse principale : test t apparié corrigé pour plis répétés. Pour le complément Friedman/Wilcoxon demandé, exécuter ensuite `src/statistics/analyze_friedman_wilcoxon.py`; ses p-values nominales et leur limite sont ajoutées au rapport principal.",
        "",
        "## Moyennes CV",
        "",
        "| Modèle | PR-AUC moyenne | ROC-AUC | MCC | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    indexed = means.pivot(index="model", columns="metric", values="value")
    for model in primary["model"]:
        report.append(
            f"| {model} | {indexed.loc[model, PRIMARY_METRIC]:.4f} | {indexed.loc[model, 'roc_auc']:.4f} | "
            f"{indexed.loc[model, 'mcc']:.4f} | {indexed.loc[model, 'precision']:.4f} | "
            f"{indexed.loc[model, 'recall']:.4f} | {indexed.loc[model, 'f1']:.4f} |"
        )
    report.extend([
        "",
        "## Pairwise results for the primary metric",
        "",
        "Positive difference means model A has greater PR-AUC than model B.",
        "",
        "| Model A | Model B | Difference | Cohen dz* | Bonferroni 95% CI | p | Holm p | Significant after Holm? |",
        "|---|---|---:|---:|---:|---:|---:|:---:|",
    ])
    for _, row in primary_tests.iterrows():
        report.append(
            f"| {row.model_a} | {row.model_b} | {row.mean_difference_a_minus_b:+.4f} | {row.cohens_dz_descriptive:+.3f} | "
            f"[{row.ci95_bonferroni_low:+.4f}, {row.ci95_bonferroni_high:+.4f}] | "
            f"{row.p_value:.4g} | {row.p_holm:.4g} | {'Yes' if row.reject_holm_0_05 else 'No'} |"
        )
    report.extend([
        "",
        "## Interprétation et limites",
        "",
        "Ces tests comparent les configurations initiales, pas des modèles réglés de manière identique. Ils tiennent approximativement compte de la dépendance des plis par la correction de variance, mais n’éliminent pas la dépendance ni le biais possible lié au choix des modèles après observation des résultats. Ils ne remplacent pas un test final indépendant.",
        "",
        "La PR-AUC moyenne la plus élevée seule ne suffit pas à déclarer un champion. Au seuil descriptif 0,5, les compromis precision/recall diffèrent fortement; le seuil métier et les coûts de fraude/fausse alerte doivent être décidés sur validation. Les probabilités ne sont pas calibrées dans ce benchmark; Brier n’est donc pas utilisé pour classer ces modèles.",
        "",
        "Les tests sur ROC-AUC, MCC, F1, precision, recall et accuracy sont dans le CSV avec correction Holm par métrique et restent exploratoires. L’interprétation principale ci-dessus porte uniquement sur la métrique primaire.",
        "",
        f"Détails par paire et métrique : `{csv_path.relative_to(ROOT).as_posix()}`.",
        "",
    ])
    report_path = OUTPUT_DIR / "benchmark_statistical_analysis.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {report_path}")
    print(f"Wrote {csv_path}")
    print("Primary metric pairwise results:")
    print(primary_tests[["model_a", "model_b", "mean_difference_a_minus_b", "p_value", "p_holm", "ci95_bonferroni_low", "ci95_bonferroni_high", "reject_holm_0_05"]].to_string(index=False))


if __name__ == "__main__":
    main()

