"""Log the provisional model-selection brief and independent-evaluation protocol."""
from __future__ import annotations
import os
from pathlib import Path
import mlflow
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
FILES=[
 ROOT/'reports/model_selection/candidate_selection_decision_brief.md',
 ROOT/'reports/model_selection/five_model_benchmark_shortlist.csv',
 ROOT/'reports/model_selection/rf_xgboost_operating_points_threshold_0_5.csv',
 ROOT/'reports/evaluation/final_independent_evaluation_protocol.md',
 ROOT/'reports/threshold_analysis/threshold_policy_pareto_front.csv',
]

def main():
 if not all(p.exists() for p in FILES): raise FileNotFoundError('Decision/evaluation artifacts are incomplete')
 uri=os.environ.get('MLFLOW_TRACKING_URI',f"sqlite:///{(ROOT/'mlflow.db').as_posix()}")
 mlflow.set_tracking_uri(uri)
 exp=mlflow.set_experiment('FinTech-Fraud-Classification')
 benchmark=pd.read_csv(FILES[1])
 policies=pd.read_csv(FILES[2])
 with mlflow.start_run(experiment_id=exp.experiment_id,run_name='candidate-selection-and-final-evaluation-preparation'):
  mlflow.set_tags({
   'project':'FinTech Fraud ML',
   'analysis_type':'provisional-candidate-selection-and-independent-test-protocol',
   'validation_status':'exploratory-no-champion',
   'production_threshold_selected':'false',
   'independent_final_evaluation_performed':'false',
  })
  mlflow.log_params({
   'business_objective':'minimize missed frauds while controlling false alerts and human review load',
   'benchmark_models':','.join(benchmark.model.astype(str)),
   'operating_point_threshold':0.5,
   'review_capacity_scenarios':'0,1,2,5,10 percent',
   'selection_status':'RF and XGBoost remain provisional candidates; no champion',
   'final_test_status':'protocol prepared; fresh independent labeled data required',
  })
  mlflow.log_metric('candidate_policy_scenarios_logged',int(len(policies)))
  for path in FILES:
   sub='candidate_selection' if 'model_selection' in path.parts else ('evaluation_protocol' if 'evaluation' in path.parts else 'supporting_analysis')
   mlflow.log_artifact(str(path),artifact_path=sub)
  rid=mlflow.active_run().info.run_id
 print(f'Logged run: {rid}')
 print(f'Experiment: FinTech-Fraud-Classification')
 print(f'Tracking URI: {uri}')
 print('No model registered or promoted by this run.')

if __name__=='__main__': main()
