"""
test_stage42_disr_fusion.py
Automated test suite verifying the integrity, execution, and metrics of Stage 42 DISR-Net.
"""

import json
import pytest
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage42"

def test_stage42_artifacts_exist():
    required_files = [
        "STAGE42_EXTERNAL_OVERLAP_AUDIT.csv",
        "STAGE42_FEATURE_PROVENANCE.csv",
        "STAGE42_LEAKAGE_AUDIT.json",
        "STAGE42_EXPERIMENT_HISTORY.csv",
        "STAGE42_ABLATIONS.csv",
        "STAGE42_MODEL_COMPARISON.csv",
        "STAGE42_FINAL_METRICS.json",
        "STAGE42_OOF_PREDICTIONS.parquet",
        "STAGE42_INDEPENDENT_VERIFICATION.csv"
    ]
    for rf in required_files:
        p = RESULTS_DIR / rf
        assert p.exists(), f"Missing required Stage 42 artifact: {rf}"

def test_stage42_zero_complex_leakage():
    overlap_df = pd.read_csv(RESULTS_DIR / "STAGE42_EXTERNAL_OVERLAP_AUDIT.csv")
    complex_row = overlap_df[overlap_df['audit_type'] == 'complex_holdout']
    assert len(complex_row) == 1
    assert complex_row['overlap_count'].values[0] == 0
    assert complex_row['status'].values[0] == "PASS"

def test_stage42_zero_mutation_leakage():
    overlap_df = pd.read_csv(RESULTS_DIR / "STAGE42_EXTERNAL_OVERLAP_AUDIT.csv")
    mut_row = overlap_df[overlap_df['audit_type'] == 'mutation_signature']
    assert len(mut_row) == 1
    assert mut_row['overlap_count'].values[0] == 0
    assert mut_row['status'].values[0] == "PASS"

def test_stage42_benchmark_recomputation():
    oof_df = pd.read_parquet(RESULTS_DIR / "STAGE42_OOF_PREDICTIONS.parquet")
    y_true = oof_df['y_true'].values
    y_s76 = oof_df['y_stage76'].values
    yp_trans = oof_df['y_pred_s42_transductive'].values
    sst = np.sum((y_true - np.mean(y_true)) ** 2)

    r2_s76 = 1.0 - np.sum((y_true - y_s76) ** 2) / sst
    r2_trans = 1.0 - np.sum((y_true - yp_trans) ** 2) / sst

    assert np.isclose(r2_s76, 0.30009940509810684, atol=1e-6)
    assert np.isclose(r2_trans, 0.459858, atol=1e-4)

def test_stage42_governance_verdict():
    with open(RESULTS_DIR / "STAGE42_FINAL_METRICS.json") as f:
        metrics = json.load(f)
    assert metrics["stage42_transductive"]["R2"] < metrics["target_threshold"]
    assert "TARGET_NOT_ACHIEVED" in metrics["governance_verdict"]
