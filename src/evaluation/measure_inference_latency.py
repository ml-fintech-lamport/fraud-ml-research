"""Measure per-request model inference latency for the calibrated fraud candidates.

Task 2 of the brief requires inference time alongside the quality metrics, and tasks 9
and 10 need a latency figure to set SLOs and Grafana thresholds against. The benchmark
records `fit_seconds` only, so this script supplies the missing measurement.

What is measured is the model call itself - `predict_proba` on the calibrated ensemble
plus the per-member calls the uncertainty score needs - and nothing else. HTTP parsing,
JSON serialisation, network time and the FastAPI stack are excluded by construction, so
these numbers are a floor for the service, not a prediction of its end-to-end latency.
The service already exposes `ml_inference_seconds` for the end-to-end figure.

Single-row latency is the number that matters: the risk service scores one transaction
per request. Batch throughput is reported as context for load testing.

Serving thread configuration is measured too, because it dominates the result. On a
one-row input a tree ensemble with `n_jobs > 1` spends most of its time dispatching
joblib threads rather than traversing trees, so the parallel setting that is right for
training is wrong for single-request serving. The artefacts carry whatever `n_jobs`
they were pickled with, and `src/service/app.py` does not override it, so the figure
reported for the artefact's own setting is what the service would actually deliver.

Run from the repository root:

    python src/evaluation/measure_inference_latency.py
"""
from __future__ import annotations

import json
import platform
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
REPORT_DIR = ROOT / "reports" / "evaluation"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

# The champion and challenger are the equal-budget artefacts registered as version 2
# (aliases champion-candidate / challenger). The November artefacts measured previously
# are NOT the champion; measuring them produced latency figures for a model nobody serves.
CANDIDATES = {
    "xgboost_equal_budget_sigmoid_calibrated_CHAMPION": ROOT / "models" / "fraud_xgboost_equal_budget_sigmoid_calibrated.joblib",
    "random_forest_equal_budget_sigmoid_calibrated_CHALLENGER": ROOT / "models" / "fraud_random_forest_equal_budget_sigmoid_calibrated.joblib",
}
WARMUP = 20
SINGLE_ROW_REPEATS = 300
BATCH_SIZES = (1, 10, 100, 1000)


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values), q))


def set_member_n_jobs(model, n_jobs: int | None) -> int | None:
    """Force n_jobs on each calibrated member's base estimator; return the previous value."""
    previous = None
    for calibrated in getattr(model, "calibrated_classifiers_", []) or []:
        estimator = getattr(calibrated, "estimator", None)
        if estimator is not None and hasattr(estimator, "n_jobs"):
            previous = estimator.n_jobs
            if n_jobs is not None:
                estimator.n_jobs = n_jobs
    return previous


def measure_single_row(model, rows: pd.DataFrame, with_uncertainty: bool) -> dict:
    """Time one-row scoring, the shape the risk service actually sends."""
    members = getattr(model, "calibrated_classifiers_", None)
    for i in range(WARMUP):
        frame = rows.iloc[[i % len(rows)]]
        model.predict_proba(frame)

    timings_ms: list[float] = []
    for i in range(SINGLE_ROW_REPEATS):
        frame = rows.iloc[[i % len(rows)]]
        started = time.perf_counter()
        model.predict_proba(frame)
        if with_uncertainty and members:
            # The service computes the disagreement score from each ensemble member,
            # so those calls are part of what a real request costs.
            np.array([m.predict_proba(frame)[0, 1] for m in members], dtype=float).std(ddof=0)
        timings_ms.append((time.perf_counter() - started) * 1000.0)

    return {
        "repeats": SINGLE_ROW_REPEATS,
        "mean_ms": round(float(np.mean(timings_ms)), 3),
        "median_ms": round(percentile(timings_ms, 50), 3),
        "p90_ms": round(percentile(timings_ms, 90), 3),
        "p95_ms": round(percentile(timings_ms, 95), 3),
        "p99_ms": round(percentile(timings_ms, 99), 3),
        "min_ms": round(min(timings_ms), 3),
        "max_ms": round(max(timings_ms), 3),
    }


def measure_batches(model, rows: pd.DataFrame) -> list[dict]:
    results = []
    for size in BATCH_SIZES:
        frame = rows.iloc[:size]
        for _ in range(3):
            model.predict_proba(frame)
        timings = []
        for _ in range(20):
            started = time.perf_counter()
            model.predict_proba(frame)
            timings.append(time.perf_counter() - started)
        total = float(np.median(timings))
        results.append({
            "batch_size": size,
            "median_total_ms": round(total * 1000.0, 3),
            "median_per_row_ms": round(total * 1000.0 / size, 4),
            "rows_per_second": round(size / total, 1),
        })
    return results


def main() -> None:
    # joblib emits a delayed/Parallel warning per tree on every call; it is noise here.
    warnings.filterwarnings("ignore", category=UserWarning)
    data = pd.read_csv(DATA_PATH, nrows=5000)
    rows = data[FEATURES].reset_index(drop=True)

    report: dict = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "measured": "model inference only: predict_proba plus the per-member calls the "
                    "uncertainty score requires. Excludes HTTP, JSON and network time.",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "warmup_calls": WARMUP,
        "candidates": {},
        "limitations": [
            "Measured on a developer machine under an unknown background load, not on "
            "the deployment target; treat these as relative figures and re-measure in "
            "the Kubernetes environment before setting an SLO.",
            "Single-process, single-request timing. It does not capture queuing, "
            "concurrency or container CPU limits.",
            "The FastAPI service reports its own end-to-end latency through the "
            "ml_inference_seconds Prometheus histogram; that is the figure to alert on.",
            "n_jobs is a serving decision, not a model property. The figures under "
            "n_jobs_forced_to_1 are what a correctly configured single-request service "
            "achieves; those under as_pickled are what the current artefacts deliver.",
        ],
    }

    for name, path in CANDIDATES.items():
        if not path.is_file():
            print(f"skipping {name}: artefact not found at {path}")
            continue
        print(f"\n=== {name} ===", flush=True)
        load_started = time.perf_counter()
        model = joblib.load(path)
        load_seconds = time.perf_counter() - load_started
        members = getattr(model, "calibrated_classifiers_", None)

        # As pickled: what the service would serve today.
        as_pickled_n_jobs = set_member_n_jobs(model, None)
        single_with = measure_single_row(model, rows, with_uncertainty=True)
        single_without = measure_single_row(model, rows, with_uncertainty=False)
        batches = measure_batches(model, rows)

        # Single-threaded: the right setting for one-row serving.
        set_member_n_jobs(model, 1)
        single_with_serial = measure_single_row(model, rows, with_uncertainty=True)
        single_without_serial = measure_single_row(model, rows, with_uncertainty=False)
        set_member_n_jobs(model, as_pickled_n_jobs)

        report["candidates"][name] = {
            "artifact": path.relative_to(ROOT).as_posix(),
            "artifact_megabytes": round(path.stat().st_size / 1_048_576, 2),
            "load_seconds": round(load_seconds, 2),
            "calibrated_ensemble_members": len(members) if members else 0,
            "n_jobs_as_pickled": as_pickled_n_jobs,
            "as_pickled": {
                "single_row_with_uncertainty": single_with,
                "single_row_probability_only": single_without,
            },
            "n_jobs_forced_to_1": {
                "single_row_with_uncertainty": single_with_serial,
                "single_row_probability_only": single_without_serial,
            },
            "batch_throughput": batches,
        }
        print(f"  artefact {report['candidates'][name]['artifact_megabytes']} MB, "
              f"load {load_seconds:.2f}s, {len(members) if members else 0} members")
        print(f"  n_jobs as pickled: {as_pickled_n_jobs}")
        print(f"  as pickled   | +uncertainty median {single_with['median_ms']:7.2f} ms  "
              f"p95 {single_with['p95_ms']:7.2f}  p99 {single_with['p99_ms']:7.2f}   "
              f"| probability only median {single_without['median_ms']:7.2f} ms")
        print(f"  n_jobs=1     | +uncertainty median {single_with_serial['median_ms']:7.2f} ms  "
              f"p95 {single_with_serial['p95_ms']:7.2f}  p99 {single_with_serial['p99_ms']:7.2f}   "
              f"| probability only median {single_without_serial['median_ms']:7.2f} ms")
        for b in batches:
            print(f"  batch {b['batch_size']:>4}: {b['median_per_row_ms']:.4f} ms/row, "
                  f"{b['rows_per_second']:.0f} rows/s")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / "inference_latency.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    flat = []
    for name, c in report["candidates"].items():
        flat.append({
            "candidate": name,
            "n_jobs_as_pickled": c["n_jobs_as_pickled"],
            "as_pickled_median_ms_with_uncertainty":
                c["as_pickled"]["single_row_with_uncertainty"]["median_ms"],
            "as_pickled_p99_ms_with_uncertainty":
                c["as_pickled"]["single_row_with_uncertainty"]["p99_ms"],
            "n_jobs1_median_ms_with_uncertainty":
                c["n_jobs_forced_to_1"]["single_row_with_uncertainty"]["median_ms"],
            "n_jobs1_p95_ms_with_uncertainty":
                c["n_jobs_forced_to_1"]["single_row_with_uncertainty"]["p95_ms"],
            "n_jobs1_p99_ms_with_uncertainty":
                c["n_jobs_forced_to_1"]["single_row_with_uncertainty"]["p99_ms"],
            "n_jobs1_median_ms_probability_only":
                c["n_jobs_forced_to_1"]["single_row_probability_only"]["median_ms"],
            "artifact_megabytes": c["artifact_megabytes"],
            "load_seconds": c["load_seconds"],
        })
    csv_path = REPORT_DIR / "inference_latency_summary.csv"
    pd.DataFrame(flat).to_csv(csv_path, index=False)
    print(f"\nReport: {out}\nSummary: {csv_path}")


if __name__ == "__main__":
    main()
