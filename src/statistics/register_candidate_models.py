"""Register the calibrated RF and XGBoost artifacts as non-promoted candidates.

This creates versioned MLflow models for integration testing. It does not assign
aliases/stages or declare a production champion.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import sys

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature

ROOT = Path(__file__).resolve().parents[2]
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
EXAMPLE = ROOT / "examples" / "predict_request.v1.json"
CANDIDATES = {
    "random_forest": ROOT / "models" / "fraud_rf_sigmoid_calibrated.joblib",
    "xgboost": ROOT / "models" / "fraud_xgb_sigmoid_calibrated.joblib",
}
TRUSTED_SKOPS_TYPES = {
    # Exact classes required by the calibrated models created by this project.
    # The tree type is trusted only for these locally trained artifacts.
    "random_forest": [
        "sklearn.calibration._CalibratedClassifier",
        "sklearn.calibration._SigmoidCalibration",
        "sklearn.model_selection._split.StratifiedKFold",
        "sklearn.tree._tree.Tree",
    ],
    "xgboost": [
        "sklearn.calibration._CalibratedClassifier",
        "sklearn.calibration._SigmoidCalibration",
        "sklearn.model_selection._split.StratifiedKFold",
        "xgboost.core.Booster",
        "xgboost.sklearn.XGBClassifier",
    ],
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()




SUPERSEDED_NOTICE = """
This script registers the NOVEMBER artefacts:

    models/fraud_rf_sigmoid_calibrated.joblib
    models/fraud_xgb_sigmoid_calibrated.joblib

Those are NOT the champion. The champion declared in
reports/model_selection/champion_decision.md is the equal-budget configuration, whose
artefacts are models/fraud_*_equal_budget_sigmoid_calibrated.joblib, and it is
registered by:

    python src/statistics/register_champion_candidate.py

Running this script against the shared MLflow server would re-create the exact defect
that was found and fixed locally: a registry whose "candidate" is a model the team is
not deploying, carrying no metrics.

If you really do want the November artefacts in the registry - for provenance, say -
re-run with --force.
"""


def main() -> None:
    if "--force" not in sys.argv:
        print(SUPERSEDED_NOTICE)
        raise SystemExit(1)
    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI",
        f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}",
    )
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    experiment = mlflow.set_experiment("FinTech-Fraud-Classification")
    request = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    input_example = pd.DataFrame(
        [{name: float(request["features"][name]) for name in FEATURES}], columns=FEATURES
    )

    for model_key, artifact_path in CANDIDATES.items():
        if not artifact_path.is_file():
            raise FileNotFoundError(artifact_path)
        registry_name = f"FinTech-Fraud-{model_key.replace('_', '-').title()}-Candidate"
        artifact_hash = file_sha256(artifact_path)
        existing = client.get_registered_model(registry_name) if any(
            model.name == registry_name for model in client.search_registered_models()
        ) else None
        if existing:
            versions = client.search_model_versions(f"name='{registry_name}'")
            same_version = next(
                (v for v in versions if v.tags.get("candidate_artifact_sha256") == artifact_hash),
                None,
            )
            if same_version:
                print(f"Already registered: {registry_name} v{same_version.version}")
                continue

        model = joblib.load(artifact_path)
        signature = infer_signature(input_example, model.predict(input_example))
        with mlflow.start_run(
            experiment_id=experiment.experiment_id,
            run_name=f"registry-candidate-{model_key}",
        ):
            mlflow.set_tags({
                "project": "FinTech Fraud ML",
                "candidate_model": model_key,
                "validation_status": "provisional-not-promoted",
                "registry_role": "integration-candidate",
            })
            mlflow.log_params({
                "artifact_filename": artifact_path.name,
                "artifact_sha256": artifact_hash,
                "calibration_method": "sigmoid",
                "uncertainty": "2 * population std across three calibrated members, clipped to [0,1]",
                "feature_contract": "V1-V28,Amount",
                "target_excluded_from_inference": "Class",
            })
            mlflow.log_artifact(str(artifact_path), artifact_path="source_joblib")
            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                signature=signature,
                input_example=input_example,
                registered_model_name=registry_name,
                tags={"candidate_status": "provisional-not-promoted"},
                skops_trusted_types=TRUSTED_SKOPS_TYPES[model_key],
            )
            run_id = mlflow.active_run().info.run_id

        versions = client.search_model_versions(f"name='{registry_name}'")
        created = next((v for v in versions if v.run_id == run_id), None)
        if created is None:
            raise RuntimeError(f"Registered version not found for {registry_name}")
        client.set_model_version_tag(registry_name, created.version, "candidate_artifact_sha256", artifact_hash)
        client.set_model_version_tag(registry_name, created.version, "validation_status", "provisional-not-promoted")
        client.update_model_version(
            name=registry_name,
            version=created.version,
            description=(
                "Calibrated candidate for integration testing only. Statistical comparison did not establish a champion; "
                "no production alias or stage assigned."
            ),
        )
        print(f"Registered {registry_name} v{created.version}: {model_info.model_uri}")

    print("Candidate model versions are registered locally; none has a production alias or stage.")
    print(f"Tracking URI: {tracking_uri}")


if __name__ == "__main__":
    main()
