"""Import helper.

`src/statistics/` shadows the standard library's `statistics` module on sys.path, so the
analysis modules are loaded by file path instead of by package name. Keeping this in one
place stops every test from repeating the dance.

Modules are exported whole as well as by function, because a test that needs to redirect
a module-level path - `analyze_cost_matrix.DATA_PATH`, for instance - has to monkeypatch
the module object itself.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src" / "statistics"


def _load(filename: str, alias: str):
    spec = importlib.util.spec_from_file_location(alias, _SRC / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analyze_benchmark = _load("analyze_benchmark.py", "_analyze_benchmark")
holm_adjust = analyze_benchmark.holm_adjust
corrected_pairwise = analyze_benchmark.corrected_pairwise

analyze_cost_matrix = _load("analyze_cost_matrix.py", "_analyze_cost_matrix")
bayes_threshold = analyze_cost_matrix.bayes_threshold
cost_at = analyze_cost_matrix.cost_at
fn_costs = analyze_cost_matrix.fn_costs
load_oof_with_amounts = analyze_cost_matrix.load_oof_with_amounts
