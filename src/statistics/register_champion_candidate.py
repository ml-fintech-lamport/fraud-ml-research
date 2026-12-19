"""Register the declared champion in the MLflow Model Registry, with an alias for MLOps.

Why this script exists
----------------------
The registry held `FinTech-Fraud-Xgboost-Candidate` v1, registered on 27 November from
`fraud_xgb_sigmoid_calibrated.joblib`. That is NOT the champion: the champion decision
(`reports/model_selection/champion_decision.md`) rests on the equal-budget tuning of
18 December, whose artefact is `fraud_xgboost_equal_budget_sigmoid_calibrated.joblib`.
Anyone pulling the registered candidate for a load test would have run the wrong model,
and the old versions carried no metrics at all.

This script logs both equal-budget finalists with a signature, an input example and the
measured metrics, registers them as new versions, and points one alias at the champion
so the deployment role has a stable handle.

What the alias does and does not mean
-------------------------------------
`champion-candidate` means: this is the model the benchmark selected, and it is the
artefact to use for integration and load testing.

It does NOT mean production approval. The independent final evaluation in
`reports/evaluation/final_independent_evaluation_protocol.md` has not been run, and no
business threshold has been agreed with the risk team. The alias is deliberately named
"candidate" for that reason, and no stage is set.

Run from the repository root:

    python src/statistics/register_champion_candidate.py
    python src/statistics/register_champion_candidate.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models.signature import infer_signature
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[2]
LOCAL_TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"


def tracking_uri() -> str:
    """The shared server when MLFLOW_TRACKING_URI is set, the local SQLite file otherwise.

    Same convention as the other logging scripts, so the whole set can be re-pointed at
    the team's MLflow by exporting one variable and nothing else.
    """
    return os.environ.get("MLFLOW_TRACKING_URI", LOCAL_TRACKING_URI)
EXPERIMENT = "FinTech-Fraud-Classification"
DATA_PATH = ROOT / "datasets" / "creditcard.csv"
COMPARISON = ROOT / "reports/calibration/equal_budget_calibration_comparison.csv"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
CHAMPION_ALIAS = "champion-candidate"
CHALLENGER_ALIAS = "challenger"

CANDIDATES = [
    {
        "role": "champion",
        "alias": CHAMPION_ALIAS,
        "registered_name": "FinTech-Fraud-Xgboost-Candidate",
        "artifact": ROOT / "models/fraud_xgboost_equal_budget_sigmoid_calibrated.joblib",
        "comparison_row": "xgboost__sigmoid",
        "algorithm": "XGBoost, equal-budget tuning, sigmoid-calibrated ensemble",
        # MLflow serialises sklearn models with skops, which refuses to store a type it
        # has not been told to trust. These are the classes this artefact is built from;
        # the same list is already recorded in the November versions' MLmodel files.
        "skops_trusted_types": [
            "sklearn.calibration._CalibratedClassifier",
            "sklearn.calibration._SigmoidCalibration",
            "sklearn.model_selection._split.StratifiedKFold",
            "xgboost.core.Booster",
            "xgboost.sklearn.XGBClassifier",
        ],
    },
    {
        "role": "challenger",
        "alias": CHALLENGER_ALIAS,
        "registered_name": "FinTech-Fraud-Random-Forest-Candidate",
        "artifact": ROOT / "models/fraud_random_forest_equal_budget_sigmoid_calibrated.joblib",
        "comparison_row": "random_forest__sigmoid",
        "algorithm": "Random Forest, equal-budget tuning, sigmoid-calibrated ensemble",
        "skops_trusted_types": [
            "sklearn.calibration._CalibratedClassifier",
            "sklearn.calibration._SigmoidCalibration",
            "sklearn.model_selection._split.StratifiedKFold",
            "sklearn.tree._tree.Tree",
        ],
    },
]

# Pinned so the shared server rebuilds the same environment. Kept in step with
# requirements.txt by hand; the registry is where DevOps reads these from.
# skops is REQUIRED, not optional: mlflow.sklearn serialises this estimator to
# model.skops, so a runtime without skops cannot load the model it just published.
# Keep this list in step with requirements-serving.txt.
PIP_REQUIREMENTS = [
    "mlflow==3.18.0", "skops==0.16.0", "scikit-learn==1.9.1", "xgboost==3.4.1",
    "numpy==2.5.5", "pandas==3.1.1", "scipy==1.18.1", "joblib==1.6.0",
]


def example_rows(n: int = 3) -> pd.DataFrame:
    """A few real feature rows, for the model signature and the serving example."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} is missing; it is needed only for the signature example"
        )
    frame = pd.read_csv(DATA_PATH, nrows=4000)
    return frame[FEATURES].head(n).astype("float64").reset_index(drop=True)


def metrics_for(row_key: str) -> dict[str, float]:
    if not COMPARISON.exists():
        return {}
    table = pd.read_csv(COMPARISON)
    match = table[table.candidate == row_key]
    if match.empty:
        return {}
    record = match.iloc[0].to_dict()
    return {k: float(v) for k, v in record.items()
            if k != "candidate" and isinstance(v, (int, float, np.floating))
            and not isinstance(v, (bool, np.bool_)) and pd.notna(v)}


def remove_duplicate_runs(client: MlflowClient, experiment_id: str) -> int:
    """Keep only the most recent run per run name."""
    by_name: dict[str, list] = {}
    for run in client.search_runs([experiment_id], max_results=1000):
        name = run.data.tags.get("mlflow.runName")
        if name:
            by_name.setdefault(name, []).append(run)
    removed = 0
    for name, runs in by_name.items():
        if len(runs) > 1:
            for stale in sorted(runs, key=lambda r: r.info.start_time)[:-1]:
                client.delete_run(stale.info.run_id)
                removed += 1
                print(f"  removed duplicate run '{name}' ({stale.info.run_id[:8]})")
    return removed


def main(dry_run: bool = False) -> None:
    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    experiment = mlflow.set_experiment(EXPERIMENT)

    missing = [c["artifact"] for c in CANDIDATES if not c["artifact"].exists()]
    if missing:
        raise FileNotFoundError(
            "Missing artefact(s); run src/calibration/calibrate_equal_budget_finalists.py "
            f"first: {[p.name for p in missing]}"
        )

    print(f"Tracking URI : {uri}"
          f"{'  (shared server)' if uri != LOCAL_TRACKING_URI else '  (local)'}")
    print(f"Experiment   : {EXPERIMENT} (id {experiment.experiment_id})\n")

    print("Registry before:")
    for name in {c["registered_name"] for c in CANDIDATES}:
        for version in client.search_model_versions(f"name='{name}'"):
            print(f"  {name} v{version.version}  aliases={list(version.aliases or [])}")

    if dry_run:
        print("\n--dry-run: nothing was written.")
        return

    print("\nCleaning duplicate runs:")
    if not remove_duplicate_runs(client, experiment.experiment_id):
        print("  none")

    example = example_rows()
    summary = []

    for candidate in CANDIDATES:
        model = joblib.load(candidate["artifact"])
        prediction = model.predict_proba(example)
        signature = infer_signature(example, prediction)
        measured = metrics_for(candidate["comparison_row"])

        run_name = f"registry-{candidate['role']}-equal-budget"
        with mlflow.start_run(experiment_id=experiment.experiment_id,
                              run_name=run_name) as run:
            mlflow.set_tags({
                "project": "FinTech Fraud ML",
                "role": candidate["role"],
                "algorithm": candidate["algorithm"],
                "selection_record": "reports/model_selection/champion_decision.md",
                "tuning_budget": "equal budget, 12 configurations per finalist",
                "calibration": "sigmoid, 3-fold ensemble",
                "feature_contract": "V1..V28 + Amount, in that order; Time is NOT an input",
                "validation_status": "candidate - independent final evaluation NOT run",
                "approved_for": "integration and load testing",
                "approved_for_production": "no",
            })
            mlflow.log_params({
                "source_artifact": candidate["artifact"].name,
                "n_features": len(FEATURES),
                "feature_order": ",".join(FEATURES),
                "calibration_method": "sigmoid",
                "serialisation": "joblib (source) / MLflow sklearn flavor (registry)",
            })
            for key, value in measured.items():
                mlflow.log_metric(key, value)

            info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                signature=signature,
                input_example=example,
                pip_requirements=PIP_REQUIREMENTS,
                skops_trusted_types=candidate["skops_trusted_types"],
                registered_model_name=candidate["registered_name"],
            )
            for report in ("reports/model_selection/champion_decision.md",
                           "reports/calibration/equal_budget_calibration_comparison.csv",
                           "reports/uncertainty/conformal_prediction_findings.md"):
                path = ROOT / report
                if path.exists():
                    mlflow.log_artifact(str(path), artifact_path="decision_record")

        version = max(client.search_model_versions(f"name='{candidate['registered_name']}'"),
                      key=lambda v: int(v.version))
        client.set_registered_model_alias(
            candidate["registered_name"], candidate["alias"], version.version
        )
        client.update_model_version(
            candidate["registered_name"], version.version,
            description=(
                f"{candidate['algorithm']}. Selected by the documented tie-break rule in "
                "reports/model_selection/champion_decision.md. Inputs: V1..V28 + Amount, "
                "in that order; Time is not an input. CANDIDATE only - the independent "
                "final evaluation has not been run and no business threshold is set."
            ),
        )
        summary.append({
            "role": candidate["role"],
            "registered_name": candidate["registered_name"],
            "version": int(version.version),
            "alias": candidate["alias"],
            "run_id": run.info.run_id,
            "model_uri": f"models:/{candidate['registered_name']}@{candidate['alias']}",
            "source_artifact": candidate["artifact"].name,
            "metrics": measured,
        })
        print(f"\n{candidate['role']}: {candidate['registered_name']} "
              f"v{version.version} <- alias '{candidate['alias']}'")
        print(f"  load with: mlflow.sklearn.load_model("
              f"\"models:/{candidate['registered_name']}@{candidate['alias']}\")")

    handoff = ROOT / "reports/handoffs/mlflow_registry_state.json"
    handoff.write_text(json.dumps({
        "tracking_uri": uri,
        "experiment": EXPERIMENT,
        "registered": summary,
        "alias_meaning": {
            CHAMPION_ALIAS: "the model the benchmark selected; use it for integration and "
                            "load testing",
            CHALLENGER_ALIAS: "retained runner-up, kept for comparison",
        },
        "not_approved_for_production": (
            "The independent final evaluation in "
            "reports/evaluation/final_independent_evaluation_protocol.md has not been run, "
            "and no business threshold has been agreed with the risk team."
        ),
        "feature_contract": {
            "inputs": FEATURES,
            "order_matters": True,
            "time_excluded": True,
        },
    }, indent=2), encoding="utf-8")
    print(f"\nHandoff written: {handoff.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    main(**vars(parser.parse_args()))
