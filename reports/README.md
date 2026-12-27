# Reports index

- `benchmarks/final/`: repeat/fold results and metadata for the required five-model benchmark, plus preliminary candidate tuning and validation artifacts.
- `calibration/`: probability calibration, reliability, uncertainty and review-coverage diagnostics for RF and XGBoost.
- `statistics/`: corrected repeated-CV pairwise comparisons and their detailed CSV.
- `validation/`: generalisation protocol: random vs group-aware vs temporal splits and the
  permuted-label negative control, answering whether the models generalise or memorise.
- `model_selection/`: the five-model shortlist, the RF/XGBoost operating points, the
  champion decision rule and record, and the class-imbalance handling decision
  (`imbalance_handling_decision.md`: what the shipped artifact does about the 0.17%
  fraud rate, what was measured and rejected, and what stays open).
- `uncertainty/`: Mondrian class-conditional conformal prediction - verified coverage
  guarantees per class, routing scenarios, and the review cost of each operating point.
- `visualization/`: PCA, t-SNE and UMAP projections coloured by out-of-fold model
  outcome, the neighbourhood-purity measurement that explains the errors, and the
  coordinates file the React dashboard consumes.
- `cost_sensitivity/`: the threshold decision priced in money - a parameterisable cost
  matrix over the champion's out-of-fold predictions, with the Bayes threshold it implies,
  the plateau of thresholds that are as good as the minimum, and the sensitivity to the one
  cost the project never measured. Read `cost_matrix_findings.md` first; it says why the
  exact argmin must not be deployed.
- `evaluation/`: the protocol to follow for the independent final evaluation.
- `threshold_analysis/`: **SUPERSEDED.** Calibrated out-of-fold scores and sensitivity
  curves for fraud recall, false alerts and human-review scenarios - computed with the
  November configurations, not the equal-budget champion, and with a review queue filled
  by the disagreement score. Kept for traceability; each report carries a banner. Read
  `uncertainty/conformal_review_routing_findings.md` instead.
- `handoffs/`: data-science and MLflow coordination notes.
- `handoffs/backend_inference_contract.md`: API contract and decisions required for Spring/FastAPI integration.
- `../src/data/prepare_simulator_holdout.py`: regenerates the local labeled simulator partition and an API request example without the target.
- `archive/`: retained internal working materials, separate from the current benchmark workflow.

See the root `README.md` for setup and reproducible commands, and `../docs/dataset-and-feature-decisions.md` for the feature contract and data assumptions.
