"""Validate tuned XGBoost on the full training partition using the finalist-check folds."""
from __future__ import annotations
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

ROOT=Path(__file__).resolve().parents[2]
DATA_PATH=ROOT/"datasets"/"creditcard.csv"
REPORT_DIR=ROOT/"reports"/"benchmarks"/"final"
FEATURES=[f"V{i}" for i in range(1,29)]+["Amount"]


def main():
    data=pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    X,y=data[FEATURES],data["Class"].astype(int)
    X_train,_X_holdout,y_train,_y_holdout=train_test_split(X,y,test_size=.20,random_state=42,stratify=y)
    X_train,y_train=X_train.reset_index(drop=True),y_train.reset_index(drop=True)
    splits=list(RepeatedStratifiedKFold(n_splits=3,n_repeats=1,random_state=42).split(X_train,y_train))
    rows=[]
    for i,(fit_idx,valid_idx) in enumerate(splits):
        X_fit,X_valid=X_train.iloc[fit_idx],X_train.iloc[valid_idx]
        y_fit,y_valid=y_train.iloc[fit_idx],y_train.iloc[valid_idx]
        seed=42+i
        ratio=float((y_fit==0).sum()/(y_fit==1).sum())
        model=XGBClassifier(
            objective="binary:logistic",eval_metric="logloss",tree_method="hist",
            n_estimators=250,learning_rate=.1,max_depth=3,min_child_weight=10,
            subsample=.85,colsample_bytree=.85,reg_lambda=5.0,
            scale_pos_weight=ratio,n_jobs=4,random_state=seed,verbosity=0,
        )
        started=time.perf_counter(); model.fit(X_fit,y_fit); fit_seconds=time.perf_counter()-started
        p=model.predict_proba(X_valid)[:,1]; pred=(p>=.5).astype(int)
        metrics={
            "pr_auc_average_precision":average_precision_score(y_valid,p),
            "roc_auc":roc_auc_score(y_valid,p),
            "precision_at_0_5":precision_score(y_valid,pred,zero_division=0),
            "recall_at_0_5":recall_score(y_valid,pred,zero_division=0),
            "f1_at_0_5":f1_score(y_valid,pred,zero_division=0),
            "mcc_at_0_5":matthews_corrcoef(y_valid,pred),
            "brier_uncalibrated":brier_score_loss(y_valid,p),
        }
        for metric,value in metrics.items():
            rows.append({"model":"xgboost_tuned","repeat":1,"fold":i+1,"seed":seed,"metric":metric,"value":float(value),"fit_seconds":fit_seconds,"scale_pos_weight":ratio})
        print(f"fold {i+1}/3 done ({fit_seconds:.1f}s)",flush=True)
    results=pd.DataFrame(rows); REPORT_DIR.mkdir(parents=True,exist_ok=True)
    detail=REPORT_DIR/"xgboost_tuned_cv_long.csv"; results.to_csv(detail,index=False)
    summary=results.groupby(["model","metric"],as_index=False)["value"].agg(mean="mean",std="std",median="median")
    summary_path=REPORT_DIR/"xgboost_tuned_cv_summary.csv"; summary.to_csv(summary_path,index=False)
    meta={"created_at_utc":datetime.now(timezone.utc).isoformat(),"reference_holdout_used":False,
          "cv":"RepeatedStratifiedKFold, 3 folds x 1 repeat, random_state=42; same folds as tuned finalist check",
          "params":{"n_estimators":250,"learning_rate":.1,"max_depth":3,"min_child_weight":10,"subsample":.85,"colsample_bytree":.85,"reg_lambda":5.0,"scale_pos_weight":"negative/positive ratio per training fold"},
          "limitations":["Three-fold confirmation only; not significance testing.","Probabilities uncalibrated; Brier score descriptive.","Threshold 0.5 fixed for descriptive metrics only."],"detail_csv":str(detail),"summary_csv":str(summary_path)}
    meta_path=REPORT_DIR/"xgboost_tuned_cv_metadata.json"; meta_path.write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print("\\nXGBoost tuned mean metrics:"); print(summary.to_string(index=False))
    print(f"\\nDetails: {detail}\\nSummary: {summary_path}")


if __name__=="__main__":main()
