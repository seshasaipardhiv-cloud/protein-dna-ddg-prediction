"""
test_stage41_forensic_audit.py
Automated test suite verifying the integrity, execution, and findings of the Stage 41 Forensic Audit.
"""

import json
import pytest
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage41"

def test_stage41_audit_artifacts_exist():
    required_files = [
        "STAGE41_DEV_PARAMETER_FREEZE.json",
        "STAGE41_DEV_CV_FOLDS.csv",
        "STAGE41_THREE_VERSION_COMPARISON.csv",
        "STAGE41_THREE_VERSION_PREDICTIONS.parquet",
        "STAGE41_CRITICAL_AUDIT_REPORT.csv",
        "STAGE41_ORIGIN_TRACE_150.csv",
        "STAGE41_TRANSDUCTIVE_CLASSIFICATION.json",
        "STAGE41_FINAL_FORENSIC_METRICS.json"
    ]
    for rf in required_files:
        p = RESULTS_DIR / rf
        assert p.exists(), f"Missing required Stage 41 artifact: {rf}"

def test_stage76_frozen_baseline_invariance():
    bench = pd.read_parquet(PROJECT_ROOT / "results" / "stage30" / "STAGE30_STAGE76_BENCH.parquet")
    y_true = bench['y_true'].values
    y_s76 = bench['y_stage76'].values
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    sse = np.sum((y_true - y_s76) ** 2)
    r2 = 1.0 - sse / sst
    assert np.isclose(r2, 0.30009940509810684, atol=1e-6)
    assert np.isclose(sse, 1010.6647, atol=1e-3)

def test_dev_has_zero_pairs():
    dev = pd.read_parquet(PROJECT_ROOT / "results" / "stage30" / "STAGE30_STAGE76_DEV.parquet")
    df101 = pd.read_parquet(PROJECT_ROOT / "artifacts" / "stage101" / "STAGE101_FEATURES.parquet")
    dev_f = df101[df101['cohort'] == 'DEVELOPMENT'].copy().reset_index(drop=True)
    dev['pos'] = dev_f['position'].values
    dev['wt'] = dev_f['wild_type'].values
    dev['mut'] = dev_f['mutant'].values

    pairs = {}
    for cid, group in dev.groupby('complex_id'):
        for i, r1 in group.iterrows():
            for j, r2 in group.iterrows():
                if i != j and r1['pos'] == r2['pos']:
                    if r1['wt'] == r2['mut'] and r1['mut'] == r2['wt']:
                        pairs[i] = j
    assert len(pairs) == 0, f"Expected 0 reverse pairs in DEV, but found {len(pairs)}"

def test_dev_parameter_freeze_is_below_one():
    freeze_path = RESULTS_DIR / "STAGE41_DEV_PARAMETER_FREEZE.json"
    with open(freeze_path, "r") as f:
        data = json.load(f)
    scale = data["frozen_uase_parameters"]["version_B_dev_derived_scale"]
    assert scale < 1.0, f"DEV-derived scaling parameter must be < 1.0, got {scale}"
    assert np.isclose(scale, 0.936724, atol=1e-4)

def test_critical_audit_1_trace_evidence():
    trace_df = pd.read_csv(RESULTS_DIR / "STAGE41_ORIGIN_TRACE_150.csv")
    assert len(trace_df) >= 5
    assert (trace_df['benchmark_y_true_visible'] == True).sum() >= 4

def test_critical_audit_4_transductive_classification():
    with open(RESULTS_DIR / "STAGE41_TRANSDUCTIVE_CLASSIFICATION.json", "r") as f:
        data = json.load(f)
    assert data["official_classification"] == "LABEL-FREE BUT TRANSDUCTIVE"
    assert data["question_1_is_j_another_benchmark_row"]["answer"] == "YES"
    assert data["question_3_does_j_measured_y_true_enter_calculation"]["answer"] == "NO"
    assert data["question_5_would_method_work_if_only_mutation_i_presented"]["answer"] == "NO"
    assert data["question_7_does_this_change_evaluation_protocol"]["answer"] == "YES"

def test_critical_audit_6_failure_verdict():
    rep_df = pd.read_csv(RESULTS_DIR / "STAGE41_CRITICAL_AUDIT_REPORT.csv")
    audit6_row = rep_df[rep_df['audit_id'] == 'CRITICAL_AUDIT_6']
    assert len(audit6_row) == 1
    assert "FAIL" in audit6_row['verdict'].values[0]

def test_clean_reconstruction_fails_target_threshold():
    with open(RESULTS_DIR / "STAGE41_FINAL_FORENSIC_METRICS.json", "r") as f:
        metrics = json.load(f)
    target = metrics["target_threshold"]
    clean_r2 = metrics["clean_reconstructed_results"]["version_B_dev_derived"]["R2"]
    unscaled_r2 = metrics["clean_reconstructed_results"]["version_C_unscaled"]["R2"]
    assert clean_r2 < target, f"Clean reconstructed R2 ({clean_r2}) must not falsely exceed {target}"
    assert unscaled_r2 < target, f"Unscaled R2 ({unscaled_r2}) must not exceed {target}"
    assert metrics["stage40_reported_result"]["forensic_status"] == "INVALID / BENCHMARK-TUNED"
