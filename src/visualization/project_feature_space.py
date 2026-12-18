"""PCA, t-SNE and UMAP projections of the fraud feature space, coloured by model behaviour.

Task 7 of the brief asks for dimensionality reduction that shows "clusters, outliers,
class separation, errors and model behavior". The last two words are the ones that make
this more than decoration, and they set the method:

  * errors are taken from OUT-OF-FOLD predictions
    (`reports/threshold_analysis/calibrated_oof_predictions.csv.gz`), averaged over the
    three repeats. A point is coloured by how the model treated it when that point was
    NOT in its training fold. Colouring by in-sample predictions would draw training
    error, which is not model behaviour but model memory;
  * the projections are fitted on the same rows, so a reader can ask "where do the
    missed frauds sit?" and get an answer about generalisation.

An honest caveat that belongs in the report
-------------------------------------------
`V1`-`V28` are themselves principal components of the original, undisclosed features.
Running PCA here is therefore PCA of a PCA: it finds the maximum-variance directions
*within an already rotated space*. That is still a legitimate 2-D summary, but it is not
"reducing raw financial data", and the figure must not be captioned as if it were.

Sampling
--------
t-SNE and UMAP do not scale to 283k rows, so the projection uses every fraud in the
training partition plus a random sample of legitimate rows. The resulting picture is
roughly 1 fraud per 50 legitimate rows instead of the real 1 per 580: **visual density
is not prevalence**, and no rate may be read off these figures.

Outputs
-------
  reports/visualization/*.png                 figures for the written report
  reports/visualization/projection_coordinates.csv.gz   tidy coordinates for the React
                                                        dashboard to render interactively
  reports/visualization/projection_metadata.json        parameters, variance, caveats

Run from the repository root:

    python src/visualization/project_feature_space.py
"""
from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
OOF_PATH = ROOT / "reports/threshold_analysis/calibrated_oof_predictions.csv.gz"
REPORT_DIR = ROOT / "reports" / "visualization"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
RANDOM_STATE = 42
TEST_SIZE = 0.20
LEGITIMATE_SAMPLE = 20_000
CHAMPION_MODEL = "xgboost"
THRESHOLD = 0.50

# Validated three-slot categorical palette (light surface), plus a recessive neutral for
# the 99.8% majority, which is context rather than a series.
#   node scripts/validate_palette.js "#257de0,#f47230,#00b894" --mode light --pairs all
#   -> no FAIL; contrast WARN answered by the legend labels and the coordinates table.
SERIES_1 = "#257de0"   # blue
SERIES_2 = "#f47230"   # orange
SERIES_3 = "#00b894"   # aqua
NEUTRAL = "#c9c9c9"    # recessive majority
SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e8e8e8"

SEQUENTIAL_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def load_sample() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Training-partition rows with out-of-fold predictions attached."""
    data = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    X_all, y_all = data[FEATURES], data[TARGET].astype(int)
    row_ids = data.index.to_numpy()
    # Same split as every other script, so source_row_id lines up with the OOF file.
    train_ids, _ = train_test_split(
        row_ids, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_all
    )

    oof = pd.read_csv(OOF_PATH)
    oof = oof[oof.model == CHAMPION_MODEL]
    # One row per transaction: mean probability and uncertainty across the three repeats.
    oof = oof.groupby("source_row_id", as_index=False).agg(
        y_true=("y_true", "first"),
        probability=("probability", "mean"),
        uncertainty=("uncertainty", "mean"),
    )
    oof = oof[oof.source_row_id.isin(train_ids)]

    frauds = oof[oof.y_true == 1]
    legitimate = oof[oof.y_true == 0].sample(
        n=min(LEGITIMATE_SAMPLE, int((oof.y_true == 0).sum())), random_state=RANDOM_STATE
    )
    sample = pd.concat([frauds, legitimate]).sort_values("source_row_id").reset_index(drop=True)

    X = data.loc[sample.source_row_id, FEATURES].reset_index(drop=True)
    y = sample.y_true.astype(int).reset_index(drop=True)
    return X, y, sample


def error_category(y_true: np.ndarray, probability: np.ndarray) -> np.ndarray:
    predicted = (probability >= THRESHOLD).astype(int)
    categories = np.full(len(y_true), "true_negative", dtype=object)
    categories[(y_true == 1) & (predicted == 1)] = "fraud_caught"
    categories[(y_true == 1) & (predicted == 0)] = "fraud_missed"
    categories[(y_true == 0) & (predicted == 1)] = "false_alert"
    return categories


def readable_limits(coords: np.ndarray, keep_visible: np.ndarray) -> tuple:
    """Axis limits that stay readable without hiding the subject of the figure.

    A few extreme legitimate transactions otherwise compress every other point into a
    corner - most visibly on PCA, whose components are unbounded. The window is the
    central 99.4% of points, widened where needed so that **every fraud stays inside**:
    frauds are what the figure is about, and clipping one to tidy the view would be a
    figure that lies. The number of points left outside is returned so the panel can
    say so.
    """
    limits, hidden = [], np.zeros(len(coords), dtype=bool)
    for axis in (0, 1):
        values = coords[:, axis]
        low, high = np.percentile(values, [0.3, 99.7])
        if keep_visible.any():
            low = min(low, values[keep_visible].min())
            high = max(high, values[keep_visible].max())
        pad = 0.04 * (high - low or 1.0)
        low, high = low - pad, high + pad
        hidden |= (values < low) | (values > high)
        limits.append((low, high))
    return limits[0], limits[1], int(hidden.sum())


def apply_limits(ax, coords: np.ndarray, keep_visible: np.ndarray) -> None:
    xlim, ylim, hidden = readable_limits(coords, keep_visible)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if hidden:
        ax.text(1.0, -0.035, f"{hidden} point(s) extrême(s) hors cadre",
                transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=7.5,
                ha="right", va="top", style="italic")


def style_axis(ax, title: str, subtitle: str | None = None) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=3, width=1.0)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    # The subtitle sits just above the axes, so the title needs room above IT, not
    # above the axes - otherwise the two overprint each other.
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=11, pad=24 if subtitle else 10,
                 loc="left", fontweight="bold")
    if subtitle:
        ax.text(0.0, 1.012, subtitle, transform=ax.transAxes, color=TEXT_SECONDARY,
                fontsize=8, va="bottom", ha="left")


def figure_by_class(embeddings: dict, y: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), facecolor=SURFACE)
    fraud = y == 1
    for ax, (name, (coords, subtitle)) in zip(axes, embeddings.items()):
        style_axis(ax, name, subtitle)
        ax.scatter(coords[~fraud, 0], coords[~fraud, 1], s=3, c=NEUTRAL,
                   linewidths=0, alpha=0.55, rasterized=True)
        ax.scatter(coords[fraud, 0], coords[fraud, 1], s=26, c=SERIES_1,
                   linewidths=0.6, edgecolors=SURFACE, alpha=0.95)
        apply_limits(ax, coords, fraud)
        ax.set_xticklabels([]); ax.set_yticklabels([])
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=5, markerfacecolor=NEUTRAL,
               markeredgecolor=NEUTRAL, label=f"Légitime  (n={int((~fraud).sum()):,})"),
        Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=SERIES_1,
               markeredgecolor=SURFACE, label=f"Fraude  (n={int(fraud.sum()):,})"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9,
               labelcolor=TEXT_PRIMARY, bbox_to_anchor=(0.5, -0.015))
    fig.suptitle("Séparation des classes dans l'espace des variables",
                 color=TEXT_PRIMARY, fontsize=13, x=0.012, ha="left", fontweight="bold")
    fig.text(0.012, 0.915, "Échantillon de visualisation : 1 fraude pour ~50 légitimes, "
                           "et non la prévalence réelle de 1 pour 580.",
             color=TEXT_SECONDARY, fontsize=9, ha="left")
    fig.tight_layout(rect=(0, 0.045, 1, 0.90))
    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def figure_by_error(embeddings: dict, categories: np.ndarray, path: Path) -> None:
    layers = [
        ("true_negative", NEUTRAL, 3, 0.5, "Vrai négatif"),
        ("false_alert", SERIES_3, 24, 0.9, "Fausse alerte"),
        ("fraud_caught", SERIES_1, 30, 0.95, "Fraude détectée"),
        ("fraud_missed", SERIES_2, 44, 1.0, "Fraude manquée"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), facecolor=SURFACE)
    for ax, (name, (coords, subtitle)) in zip(axes, embeddings.items()):
        style_axis(ax, name, subtitle)
        for key, colour, size, alpha, _ in layers:
            mask = categories == key
            if not mask.any():
                continue
            ax.scatter(coords[mask, 0], coords[mask, 1], s=size, c=colour,
                       linewidths=0 if key == "true_negative" else 0.7,
                       edgecolors="none" if key == "true_negative" else SURFACE,
                       alpha=alpha, rasterized=(key == "true_negative"),
                       marker="X" if key == "fraud_missed" else "o")
        apply_limits(ax, coords, categories != "true_negative")
        ax.set_xticklabels([]); ax.set_yticklabels([])
    handles = [
        Line2D([], [], marker="X" if key == "fraud_missed" else "o", linestyle="",
               markersize=5 if key == "true_negative" else 8,
               markerfacecolor=colour, markeredgecolor=SURFACE if key != "true_negative" else colour,
               label=f"{label}  (n={int((categories == key).sum()):,})")
        for key, colour, _, _, label in layers
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9,
               labelcolor=TEXT_PRIMARY, bbox_to_anchor=(0.5, -0.015))
    fig.suptitle("Comportement du modèle : où se situent les erreurs",
                 color=TEXT_PRIMARY, fontsize=13, x=0.012, ha="left", fontweight="bold")
    fig.text(0.012, 0.915, "Prédictions hors pli du champion XGBoost calibré, au seuil 0,5 — "
                           "chaque point est jugé par un modèle qui ne l'avait pas vu.",
             color=TEXT_SECONDARY, fontsize=9, ha="left")
    fig.tight_layout(rect=(0, 0.045, 1, 0.90))
    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def figure_by_probability(embeddings: dict, probability: np.ndarray, path: Path) -> None:
    ramp = LinearSegmentedColormap.from_list("fraud_blue", SEQUENTIAL_BLUE)
    order = np.argsort(probability)  # draw high-risk points last so they stay visible
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), facecolor=SURFACE)
    # Fixed geometry: letting colorbar(ax=axes) steal space reflowed the panels up into
    # the title and pushed the last one off the right edge.
    fig.subplots_adjust(left=0.022, right=0.985, top=0.775, bottom=0.185, wspace=0.07)
    scatter = None
    for ax, (name, (coords, subtitle)) in zip(axes, embeddings.items()):
        style_axis(ax, name, subtitle)
        scatter = ax.scatter(coords[order, 0], coords[order, 1], s=6,
                             c=probability[order], cmap=ramp, vmin=0.0, vmax=1.0,
                             linewidths=0, alpha=0.85, rasterized=True)
        apply_limits(ax, coords, probability >= THRESHOLD)
        ax.set_xticklabels([]); ax.set_yticklabels([])
    bar_axes = fig.add_axes((0.30, 0.085, 0.40, 0.022))
    bar = fig.colorbar(scatter, cax=bar_axes, orientation="horizontal")
    bar.set_label("Probabilité de fraude hors pli", color=TEXT_PRIMARY, fontsize=9)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=3)
    fig.suptitle("Score de risque projeté sur l'espace des variables",
                 color=TEXT_PRIMARY, fontsize=13, x=0.012, y=0.975, ha="left",
                 fontweight="bold")
    fig.text(0.012, 0.925, "Probabilité hors pli du champion XGBoost calibré. Les points "
                           "à risque élevé sont tracés en dernier pour rester visibles "
                           "sous la masse légitime.",
             color=TEXT_SECONDARY, fontsize=9, ha="left")
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main(recompute: bool = False) -> None:
    warnings.filterwarnings("ignore")
    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)
    if not OOF_PATH.exists():
        raise FileNotFoundError(
            f"{OOF_PATH} is missing; run src/statistics/analyze_threshold_tradeoffs.py first"
        )

    X, y, sample = load_sample()
    print(f"projection sample: {len(X)} rows, {int(y.sum())} frauds "
          f"({int((y == 0).sum())} legitimate)", flush=True)

    scaled = StandardScaler().fit_transform(X.to_numpy(dtype=np.float64))
    y_array, probability = y.to_numpy(), sample.probability.to_numpy()
    categories = error_category(y_array, probability)
    counts = pd.Series(categories).value_counts().to_dict()
    print("out-of-fold outcome counts:", counts, flush=True)

    coordinates_path = REPORT_DIR / "projection_coordinates.csv.gz"
    metadata_path = REPORT_DIR / "projection_metadata.json"
    cached = coordinates_path.exists() and metadata_path.exists() and not recompute
    if cached:
        # t-SNE and UMAP cost about six minutes together; re-rendering the figures
        # should not pay that again just to move a label.
        previous = pd.read_csv(coordinates_path)
        if not previous.source_row_id.equals(sample.source_row_id.astype(previous.source_row_id.dtype)):
            print("cached coordinates do not match the current sample; recomputing", flush=True)
            cached = False
    if cached:
        print(f"reusing cached coordinates from {coordinates_path.name} "
              f"(pass --recompute to redo the projections)", flush=True)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        pca_coords = previous[["pca_x", "pca_y"]].to_numpy()
        tsne_coords = previous[["tsne_x", "tsne_y"]].to_numpy()
        umap_coords = previous[["umap_x", "umap_y"]].to_numpy()
        variance = np.array(metadata["methods"]["pca"]["explained_variance_ratio"])
        timings = {k: metadata["methods"][k]["seconds"] for k in ("pca", "tsne", "umap")}
        embeddings = {
            "PCA": (pca_coords,
                    f"{variance.sum()*100:.1f} % de variance expliquee "
                    f"(CP1 {variance[0]*100:.1f} %, CP2 {variance[1]*100:.1f} %)"
                    .replace("expliquee", "expliqu\u00e9e")),
            "t-SNE": (tsne_coords, "perplexit\u00e9 30 \u2014 distances et tailles non interpr\u00e9tables"),
            "UMAP": (umap_coords, "n_neighbors 15, min_dist 0,1 \u2014 distances globales approximatives"),
        }
        write_figures_and_files(embeddings, y_array, categories, probability, sample,
                                pca_coords, tsne_coords, umap_coords, variance, timings,
                                counts, coordinates_path)
        return

    timings, embeddings = {}, {}

    started = time.perf_counter()
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_coords = pca.fit_transform(scaled)
    timings["pca"] = round(time.perf_counter() - started, 1)
    variance = pca.explained_variance_ratio_
    embeddings["PCA"] = (
        pca_coords,
        f"{variance.sum()*100:.1f} % de variance expliquée "
        f"(CP1 {variance[0]*100:.1f} %, CP2 {variance[1]*100:.1f} %)",
    )
    print(f"PCA done in {timings['pca']}s, explained variance "
          f"{variance.sum()*100:.1f}%", flush=True)

    started = time.perf_counter()
    tsne_coords = TSNE(
        n_components=2, perplexity=30, learning_rate="auto", init="pca",
        max_iter=1000, random_state=RANDOM_STATE,
    ).fit_transform(scaled)
    timings["tsne"] = round(time.perf_counter() - started, 1)
    embeddings["t-SNE"] = (tsne_coords, "perplexité 30 — distances et tailles non interprétables")
    print(f"t-SNE done in {timings['tsne']}s", flush=True)

    started = time.perf_counter()
    import umap
    umap_coords = umap.UMAP(
        n_components=2, n_neighbors=15, min_dist=0.1, metric="euclidean",
        random_state=RANDOM_STATE,
    ).fit_transform(scaled)
    timings["umap"] = round(time.perf_counter() - started, 1)
    embeddings["UMAP"] = (umap_coords, "n_neighbors 15, min_dist 0,1 — distances globales approximatives")
    print(f"UMAP done in {timings['umap']}s", flush=True)

    write_figures_and_files(embeddings, y_array, categories, probability, sample,
                            pca_coords, tsne_coords, umap_coords, variance, timings,
                            counts, coordinates_path)


def write_figures_and_files(embeddings, y_array, categories, probability, sample,
                            pca_coords, tsne_coords, umap_coords, variance, timings,
                            counts, coordinates_path) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    figure_by_class(embeddings, y_array, REPORT_DIR / "projection_class_separation.png")
    figure_by_error(embeddings, categories, REPORT_DIR / "projection_model_errors.png")
    figure_by_probability(embeddings, probability, REPORT_DIR / "projection_risk_score.png")

    coordinates = pd.DataFrame({
        "source_row_id": sample.source_row_id.to_numpy(),
        "y_true": y_array,
        "oof_probability": probability,
        "oof_uncertainty": sample.uncertainty.to_numpy(),
        "outcome": categories,
        "pca_x": pca_coords[:, 0], "pca_y": pca_coords[:, 1],
        "tsne_x": tsne_coords[:, 0], "tsne_y": tsne_coords[:, 1],
        "umap_x": umap_coords[:, 0], "umap_y": umap_coords[:, 1],
    })
    coordinates.to_csv(coordinates_path, index=False, compression="gzip")

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Task 7 - dimensionality reduction showing class separation, clusters, "
                   "outliers and model behaviour",
        "sample": {
            "rows": int(len(y_array)), "frauds": int((y_array == 1).sum()),
            "legitimate": int((y_array == 0).sum()),
            "legitimate_sampling": f"random {LEGITIMATE_SAMPLE} of the training partition",
            "ratio_in_figure": "about 1 fraud per 50 legitimate rows",
            "real_prevalence": "1 fraud per about 580 transactions",
            "warning": "Visual density is NOT prevalence. No rate may be read off these figures.",
        },
        "error_colouring": {
            "source": OOF_PATH.relative_to(ROOT).as_posix(),
            "model": CHAMPION_MODEL,
            "aggregation": "mean probability over the three repeats",
            "threshold": THRESHOLD,
            "why_out_of_fold": "Each point is coloured by how the model treated it while that "
                               "point was outside its training fold, so the figure shows "
                               "generalisation rather than memorisation.",
            "counts": {k: int(v) for k, v in counts.items()},
        },
        "methods": {
            "pca": {"n_components": 2, "explained_variance_ratio": variance.tolist(),
                    "explained_variance_total": float(variance.sum()),
                    "seconds": timings["pca"]},
            "tsne": {"perplexity": 30, "init": "pca", "max_iter": 1000,
                     "seconds": timings["tsne"]},
            "umap": {"n_neighbors": 15, "min_dist": 0.1, "metric": "euclidean",
                     "seconds": timings["umap"]},
        },
        "palette": {
            "validated_with": 'scripts/validate_palette.js "#257de0,#f47230,#00b894" '
                              "--mode light --pairs all (no FAIL)",
            "fraud_caught": SERIES_1, "fraud_missed": SERIES_2,
            "false_alert": SERIES_3, "true_negative": NEUTRAL,
            "sequential_ramp": SEQUENTIAL_BLUE,
            "note": "The React dashboard should reuse these values so the web view and the "
                    "report read as one system.",
        },
        "caveats": [
            "V1-V28 are already principal components of the original undisclosed features, "
            "so PCA here is a PCA of a PCA: it finds maximum-variance directions inside an "
            "already rotated space, not a reduction of raw financial data.",
            "In t-SNE, distances between clusters and the apparent size of clusters carry no "
            "meaning; only local neighbourhoods do. The same holds more weakly for UMAP.",
            "t-SNE has no out-of-sample extension, so new transactions cannot be placed on "
            "that panel without recomputing it. PCA and UMAP can transform new points.",
            "Both t-SNE and UMAP are stochastic; the random seed is fixed, but a different "
            "seed gives a different-looking map of the same structure.",
            "Separation visible in two dimensions understates what a model exploits in 29; "
            "weak visual separation is not evidence that a model cannot classify.",
        ],
        "outputs": [
            "reports/visualization/projection_class_separation.png",
            "reports/visualization/projection_model_errors.png",
            "reports/visualization/projection_risk_score.png",
            coordinates_path.relative_to(ROOT).as_posix(),
        ],
    }
    (REPORT_DIR / "projection_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"\nFigures and coordinates in {REPORT_DIR}")
    for name in metadata["outputs"]:
        print(f"  {name}")


if __name__ == "__main__":
    import sys
    main(recompute="--recompute" in sys.argv)
