"""Import helper.

`src/statistics/` shadows the standard library's `statistics` module on sys.path, so the
analysis module is loaded by file path instead of by package name. Keeping this in one
place stops every test from repeating the dance.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "src" / "statistics" / "analyze_benchmark.py"
_spec = importlib.util.spec_from_file_location("_analyze_benchmark", _PATH)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

holm_adjust = _module.holm_adjust
corrected_pairwise = _module.corrected_pairwise
