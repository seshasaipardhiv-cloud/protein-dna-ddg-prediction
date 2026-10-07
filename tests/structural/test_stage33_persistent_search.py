"""
test_stage33_persistent_search.py
Automated pytest test suite verifying Stage 33 governance, clean-room standards,
and evaluation artifacts.
"""

import json
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage33"

def test_stage33_artifacts_exist():
    required_files = [
        "STAGE33_EXTERNAL_OVERLAP_AUDIT.csv",
        "STAGE33_EXPERIMENT_HISTORY.csv",
        "STAGE33_ABLATIONS.csv",
        "STAGE33_FINAL_METRICS.json",
        "STAGE33_OOF_PREDICTIONS.parquet",
        "STAGE33_INDEPENDENT_VERIFICATION.csv",
        "STAGE33_LEAKAGE_AUDIT.json"
    ]
    for fname in required_files:
        assert (RESULTS_DIR / fname).exists(), f"Missing required artifact: {fname}"

def test_stage33_zero_complex_leakage():
    audit_df = pd.read_csv(RESULTS_DIR / "STAGE33_EXTERNAL_OVERLAP_AUDIT.csv")
    row = audit_df[audit_df['audit_component'] == "Complex Holdout Separation"].iloc[0]
    assert row['overlap_count'] == 0
    assert row['passed']

def test_stage33_independent_verification_exact():
    ver_df = pd.read_csv(RESULTS_DIR / "STAGE33_INDEPENDENT_VERIFICATION.csv")
    s76 = ver_df[ver_df['model_name'] == "Stage_76_Historical_Anchor"].iloc[0]
    assert pytest.approx(s76['R2'], 1e-5) == 0.300099
    assert pytest.approx(s76['SSE'], 1e-3) == 1010.665

def test_stage33_governance_target_honest_reporting():
    metrics = json.load(open(RESULTS_DIR / "STAGE33_FINAL_METRICS.json"))
    assert not metrics['stage33_champion']['target_met']
    assert metrics['stage33_champion']['remaining_gap'] > 0.15
    assert metrics['governance_verdict'] == "YELLOW_SEARCH_ACTIVE_BELOW_TARGET"
