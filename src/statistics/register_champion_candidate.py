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
    python src/statistics/register_champion_candidate.py --prune-duplicates --dry-run
    python src/statistics/register_champion_candidate.py --prune-duplicates
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from datetime import datetime, timezone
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


# --- Deletion safety -------------------------------------------------------
# This script runs against the team's shared MLflow server, where other people log
# runs into the same experiment. "Keep only the most recent run per name" is
# therefore not local housekeeping: a colleague's run can carry the same name and
# would be destroyed. Five rules constrain every deletion below.
#
#   1. Nothing is deleted unless --prune-duplicates is passed.
#   2. --dry-run lists what would be deleted (run_id, name, start time) and deletes
#      nothing.
#   3. Only runs tagged as created by THIS script for THIS user are candidates. A
#      run without both tags is never touched, whoever owns it - including the runs
#      written before this safeguard existed.
#   4. A tracking URI that is not the local SQLite file requires a typed
#      confirmation, or an explicit --yes.
#   5. Only individual runs are ever deleted. Never an experiment, never a
#      registered model, never a model version.
OWNER_TAG = "registered_by"
SCRIPT_TAG = "registered_by_script"
PROVENANCE_SCRIPT = "src/statistics/register_champion_candidate.py"

# The only run names this script writes, and so the only ones it may ever prune.
RUN_NAMES = frozenset({
    "registry-champion-equal-budget", "registry-challenger-equal-budget",
})


def provenance_tags() -> dict[str, str]:
    """Tags marking a run as written by this script, for the current user.

    The identity is the MLflow account where one is configured, so runs stay
    attributable per person on the shared server, and the OS user locally.
    """
    owner = os.environ.get("MLFLOW_TRACKING_USERNAME") or getpass.getuser()
    return {OWNER_TAG: owner, SCRIPT_TAG: PROVENANCE_SCRIPT}


def own_runs(client: MlflowClient, experiment_id: str) -> list:
    """Runs this script wrote for this user, and nobody else's.

    The server-side filter uses only the constant script tag, never the user name,
    so a user name cannot widen or break the query. Ownership is then checked here.
    """
    owner = provenance_tags()[OWNER_TAG]
    runs = client.search_runs(
        [experiment_id],
        filter_string=f"tags.{SCRIPT_TAG} = '{PROVENANCE_SCRIPT}'",
        max_results=1000,
    )
    return [r for r in runs if r.data.tags.get(OWNER_TAG) == owner]


def describe_run(run) -> str:
    started = datetime.fromtimestamp(run.info.start_time / 1000, tz=timezone.utc)
    name = run.data.tags.get("mlflow.runName", "?")
    return f"{run.info.run_id}  {name:<32}  {started:%Y-%m-%d %H:%M:%S} UTC"


def confirm_shared_server(uri: str, count: int, assume_yes: bool) -> bool:
    """Require an explicit confirmation before deleting on a non-local server."""
    if uri == LOCAL_TRACKING_URI:
        return True
    print(f"\n  The tracking URI is NOT the local file: {uri}")
    print(f"  {count} run(s) would be permanently deleted on a shared server.")
    if assume_yes:
        print("  --yes was given: proceeding.")
        return True
    if not sys.stdin.isatty():
        print("  Refusing: no terminal to confirm on. Re-run with --yes if this is "
              "intended.")
        return False
    return input("  Type DELETE to confirm, anything else to skip: ").strip() == "DELETE"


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


def prune_duplicate_runs(client: MlflowClient, experiment_id: str, uri: str,
                         dry_run: bool, assume_yes: bool) -> int:
    """Keep the most recent of this script's own runs per name. See the five rules above.

    Was remove_duplicate_runs, which searched the whole experiment and deleted by run
    name alone: on the shared server that could delete a colleague's run that happened
    to carry the same name. It is now scoped to runs this script wrote for this user,
    and dry_run is honoured inside the function, not only by the caller.
    """
    by_name: dict[str, list] = {}
    for run in own_runs(client, experiment_id):
        name = run.data.tags.get("mlflow.runName")
        if name in RUN_NAMES:
            by_name.setdefault(name, []).append(run)

    stale = []
    for runs in by_name.values():
        if len(runs) > 1:
            stale.extend(sorted(runs, key=lambda r: r.info.start_time)[:-1])
    if not stale:
        print("  nothing to prune: no duplicate run of this script, for this user")
        return 0

    print(f"  {len(stale)} duplicate run(s) of this script, for this user:")
    for run in sorted(stale, key=lambda r: r.info.start_time):
        print(f"    {describe_run(run)}")
    if dry_run:
        print("  --dry-run: nothing was deleted.")
        return 0
    if not confirm_shared_server(uri, len(stale), assume_yes):
        print("  not confirmed: nothing was deleted.")
        return 0
    for run in stale:
        client.delete_run(run.info.run_id)
    print(f"  deleted {len(stale)} run(s)")
    return len(stale)


def main(dry_run: bool = False, prune_duplicates: bool = False,
         assume_yes: bool = False) -> None:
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

    # Reported before the dry-run exit, so --dry-run shows the deletion plan instead
    # of returning without ever computing it.
    print("\nDuplicate runs:")
    if prune_duplicates:
        prune_duplicate_runs(client, experiment.experiment_id, uri,
                             dry_run=dry_run, assume_yes=assume_yes)
    else:
        print("  kept. Nothing is deleted without --prune-duplicates.")

    if dry_run:
        print("\n--dry-run: nothing was written, nothing was deleted.")
        return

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
            mlflow.set_tags(provenance_tags())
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
            "alias_local": candidate["alias"],
            "run_id": run.info.run_id,
            # Pinned version, not the alias: an alias can be repointed at another
            # version without the service noticing, and version numbers restart on
            # a new server.
            "model_uri": f"models:/{candidate['registered_name']}/{version.version}",
            "source_artifact": candidate["artifact"].name,
            "metrics": measured,
        })
        print(f"\n{candidate['role']}: {candidate['registered_name']} "
              f"v{version.version}  (local alias '{candidate['alias']}')")
        print(f"  deploy with: mlflow.sklearn.load_model("
              f"\"models:/{candidate['registered_name']}/{version.version}\")")
        print("  the alias is a local marker; deployments pin the version")

    handoff = ROOT / "reports/handoffs/mlflow_registry_state.json"
    handoff.write_text(json.dumps({
        # Never the live tracking URI: on the shared server that is the cluster URL,
        # which must not be committed. A fixed placeholder keeps this file portable.
        "tracking_uri_local": "sqlite:///<repo>/mlflow.db",
        "tracking_uri_note": ("The shared server URL is never recorded here; it is read "
                              "from MLFLOW_TRACKING_URI at run time."),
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
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="show what would be written and deleted, change nothing")
    parser.add_argument(
        "--prune-duplicates", action="store_true",
        help="delete this script's own duplicate runs for this user; off by default")
    parser.add_argument(
        "--yes", dest="assume_yes", action="store_true",
        help="skip the typed confirmation required on a non-local tracking URI")
    main(**vars(parser.parse_args()))
