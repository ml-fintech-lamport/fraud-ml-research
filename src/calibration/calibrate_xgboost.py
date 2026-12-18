"""Train sigmoid-calibrated tuned XGBoost and ensemble-disagreement uncertainty."""
from __future__ import annotations
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"datasets"/"creditcard.csv"
REPORTS=ROOT/"reports"/"calibration"
MODELS=ROOT/"models"
FEATURES=[f"V{i}" for i in range(1,29)]+["Amount"]


def main():
    data=pd.read_csv(DATA).drop_duplicates().reset_index(drop=True)
    X,y=data[FEATURES],data["Class"].astype(int)
    X_train,X_holdout,y_train,y_holdout=train_test_split(X,y,test_size=.20,random_state=42,stratify=y)
    ratio=float((y_train==0).sum()/(y_train==1).sum())
    base=XGBClassifier(
        objective="binary:logistic",eval_metric="logloss",tree_method="hist",
        n_estimators=250,learning_rate=.1,max_depth=3,min_child_weight=10,
        subsample=.85,colsample_bytree=.85,reg_lambda=5.0,scale_pos_weight=ratio,
        n_jobs=4,random_state=2027,verbosity=0,
    )
    calibration=CalibratedClassifierCV(
        estimator=base,method="sigmoid",
        cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=2027),ensemble=True,
    )
    started=time.perf_counter(); calibration.fit(X_train,y_train); fit_seconds=time.perf_counter()-started
    member_p=np.vstack([m.predict_proba(X_holdout)[:,1] for m in calibration.calibrated_classifiers_])
    uncertainty=np.clip(2*member_p.std(axis=0),0,1)
    MODELS.mkdir(parents=True,exist_ok=True); REPORTS.mkdir(parents=True,exist_ok=True)
    model_path=MODELS/"fraud_xgb_sigmoid_calibrated.joblib"
    joblib.dump(calibration,model_path)
    report={
        "created_at_utc":datetime.now(timezone.utc).isoformat(),
        "model":"Tuned XGBoost + sigmoid CalibratedClassifierCV (3-fold ensemble)",
        "base_model_params":{"n_estimators":250,"learning_rate":.1,"max_depth":3,"min_child_weight":10,"subsample":.85,"colsample_bytree":.85,"reg_lambda":5.0,"scale_pos_weight":ratio},
        "training":{"rows":len(X_train),"frauds":int(y_train.sum()),"calibration_method":"sigmoid","cv_folds":3,"fit_seconds":fit_seconds},
        "reference_holdout":{"rows":len(X_holdout),"frauds":int(y_holdout.sum()),"note":"Not used to fit or calibrate; previously inspected for earlier baselines, diagnostic only."},
        "probability_definition":"Mean calibrated probability from three calibrated fold models.",
        "uncertainty_definition":"2 times population standard deviation across three calibrated fold-model probabilities, clipped to [0,1]; disagreement proxy, not error probability.",
        "reference_holdout_uncertainty_mean":float(uncertainty.mean()),
        "reference_holdout_uncertainty_p90":float(np.quantile(uncertainty,.90)),
        "model_artifact":str(model_path),
        "limitations":["Provisional candidate pending statistical review.","Holdout is diagnostic and is not an untouched final test.","Uncertainty review thresholds are not selected."],
    }
    report_path=REPORTS/"xgboost_calibration_uncertainty.json"
    report_path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
