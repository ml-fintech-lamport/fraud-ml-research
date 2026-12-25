"""Supplement repeated-CV benchmark with Friedman and paired Wilcoxon tests.

The 15 repeated-CV test folds are treated as matched blocks to meet the project
protocol. Because folds/repetitions overlap on one dataset, these p-values are
nominal and are reported alongside the Nadeau-Bengio corrected analysis.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "reports/benchmarks/final/benchmark_metrics_long.csv"
OUT = ROOT / "reports/statistics"
METRICS = ["pr_auc_average_precision", "roc_auc", "mcc", "f1", "precision", "recall", "accuracy"]
ALPHA = 0.05


def holm(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adj_sorted = np.maximum.accumulate(np.minimum(1.0, (len(p) - np.arange(len(p))) * p[order]))
    adjusted = np.empty_like(adj_sorted)
    adjusted[order] = adj_sorted
    return adjusted.tolist()


def signed_rank_biserial(d: np.ndarray) -> float:
    nonzero = d[d != 0]
    if not len(nonzero):
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    w_plus = ranks[nonzero > 0].sum()
    w_minus = ranks[nonzero < 0].sum()
    return float((w_plus - w_minus) / (w_plus + w_minus)) if w_plus + w_minus else 0.0


def main() -> None:
    data = pd.read_csv(INPUT)
    if data.duplicated(["model", "repeat", "fold", "metric"]).any():
        raise ValueError("Duplicate model/repeat/fold/metric observations")
    folds_by_metric = {}
    for metric in METRICS:
        part = data[data.metric == metric]
        wide = part.pivot(index=["repeat", "fold"], columns="model", values="value").sort_index()
        if wide.isna().any().any() or len(wide) != 15 or wide.shape[1] != 5:
            raise ValueError(f"Expected 15 complete paired folds and 5 models for {metric}")
        folds_by_metric[metric] = wide

    omnibus = []
    pairwise = []
    for metric, wide in folds_by_metric.items():
        models = list(wide.columns)
        stat = friedmanchisquare(*(wide[m].to_numpy() for m in models))
        k, n = len(models), len(wide)
        omnibus.append({
            "metric": metric,
            "n_paired_folds": n,
            "n_models": k,
            "friedman_statistic": float(stat.statistic),
            "degrees_of_freedom": k - 1,
            "p_value_nominal": float(stat.pvalue),
            "kendalls_w_effect_size": float(stat.statistic / (n * (k - 1))),
            "holm_family": "7 Friedman omnibus metrics",
        })
        for a, b in itertools.combinations(models, 2):
            d = (wide[a] - wide[b]).to_numpy(dtype=float)
            if np.all(d == 0):
                w_stat, p_value = 0.0, 1.0
                median_d = 0.0
            else:
                result = wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="auto")
                w_stat, p_value = float(result.statistic), float(result.pvalue)
                median_d = float(np.median(d))
            pairwise.append({
                "metric": metric,
                "model_a": a,
                "model_b": b,
                "n_paired_folds": n,
                "median_difference_a_minus_b": median_d,
                "wilcoxon_statistic": w_stat,
                "p_value_nominal": p_value,
                "rank_biserial_effect_a_minus_b": signed_rank_biserial(d),
                "holm_family": f"10 Wilcoxon pairs for {metric}",
            })

    omnibus_df = pd.DataFrame(omnibus)
    omnibus_df["p_holm_across_metrics"] = holm(omnibus_df.p_value_nominal.tolist())
    omnibus_df["reject_holm_0_05"] = omnibus_df.p_holm_across_metrics < ALPHA
    pair_df = pd.DataFrame(pairwise)
    pair_df["p_holm_within_metric"] = np.nan
    pair_df["reject_holm_0_05"] = False
    for metric, idx in pair_df.groupby("metric").groups.items():
        adjusted = holm(pair_df.loc[idx, "p_value_nominal"].tolist())
        pair_df.loc[idx, "p_holm_within_metric"] = adjusted
        pair_df.loc[idx, "reject_holm_0_05"] = np.asarray(adjusted) < ALPHA

    OUT.mkdir(parents=True, exist_ok=True)
    omnibus_path = OUT / "benchmark_friedman_results.csv"
    pair_path = OUT / "benchmark_wilcoxon_pairwise.csv"
    omnibus_df.to_csv(omnibus_path, index=False)
    pair_df.to_csv(pair_path, index=False)

    primary = omnibus_df.loc[omnibus_df.metric == "pr_auc_average_precision"].iloc[0]
    primary_pairs = pair_df[pair_df.metric == "pr_auc_average_precision"].sort_values("p_holm_within_metric")
    lines = [
        "## Analyse complémentaire demandée : Friedman et Wilcoxon",
        "",
        "Les tests ci-dessous complètent le test t apparié corrigé de Nadeau–Bengio déjà présenté plus haut; ils ne le remplacent pas. Pour répondre au cahier des charges, les 15 plis appariés (5 plis × 3 répétitions) sont utilisés comme blocs de comparaison entre les cinq modèles. Friedman est appliqué à chaque métrique; les comparaisons post-hoc utilisent Wilcoxon apparié avec correction de Holm sur les 10 paires, séparément par métrique. Les sept tests omnibus Friedman reçoivent aussi une correction de Holm. Kendall W mesure l’effet omnibus; la différence médiane et la corrélation rang-bisériale résument les effets pairwise.",
        "",
        "**Limite d’interprétation :** ces rangs et p-values sont nominaux, car les plis et répétitions partagent les mêmes observations et leurs ensembles d’entraînement se recouvrent. Le test corrigé déjà rapporté reste l’analyse qui tient explicitement compte de cette dépendance. Avec un seul jeu de données, ni cette analyse ni la précédente ne remplacent une évaluation finale indépendante.",
        "",
        f"Pour la métrique primaire PR-AUC, Friedman donne Q={primary.friedman_statistic:.4f}, p={primary.p_value_nominal:.4g}, p Holm inter-métriques={primary.p_holm_across_metrics:.4g}, Kendall W={primary.kendalls_w_effect_size:.4f}.",
        "",
        "### Wilcoxon post-hoc pour la PR-AUC",
        "",
        "Une différence médiane positive signifie que le modèle A a une PR-AUC supérieure au modèle B.",
        "",
        "| Modèle A | Modèle B | Différence médiane | Rang-bisérial | p nominale | p Holm | Concluant après Holm ? |",
        "|---|---|---:|---:|---:|---:|:---:|",
    ]
    for _, r in primary_pairs.iterrows():
        lines.append(f"| {r.model_a} | {r.model_b} | {r.median_difference_a_minus_b:+.4f} | {r.rank_biserial_effect_a_minus_b:+.3f} | {r.p_value_nominal:.4g} | {r.p_holm_within_metric:.4g} | {'Oui' if r.reject_holm_0_05 else 'Non'} |")
    lines.extend([
        "",
        "Les résultats complets pour toutes les métriques figurent dans `benchmark_friedman_results.csv` et `benchmark_wilcoxon_pairwise.csv`. Les IC simultanés à 95 % et les tailles d’effet Cohen dz de l’analyse corrigée sont conservés dans `benchmark_pairwise_tests.csv`; les deux méthodes sont présentées séparément et ne doivent pas être mélangées comme si elles provenaient du même test.",
    ])
    section = "\n".join(lines)
    report_path = OUT / "benchmark_statistical_analysis.md"
    report = report_path.read_text(encoding="utf-8")
    start = "## Analyse complémentaire demandée : Friedman et Wilcoxon"
    if start in report:
        report = report.split(start)[0].rstrip()
    report_path.write_text(report.rstrip() + "\n\n" + section + "\n", encoding="utf-8")
    print(f"Wrote {omnibus_path}")
    print(f"Wrote {pair_path}")
    print(f"Updated {report_path}")
    print(omnibus_df[["metric", "friedman_statistic", "p_value_nominal", "p_holm_across_metrics", "kendalls_w_effect_size"]].to_string(index=False))
    print("\nPrimary PR-AUC Wilcoxon:")
    print(primary_pairs[["model_a", "model_b", "median_difference_a_minus_b", "p_holm_within_metric", "reject_holm_0_05"]].to_string(index=False))


if __name__ == "__main__":
    main()
