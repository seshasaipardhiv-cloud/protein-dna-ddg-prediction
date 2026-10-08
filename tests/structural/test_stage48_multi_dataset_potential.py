"""
test_stage48_multi_dataset_potential.py
Automated test suite verifying the integrity, execution, thermodynamic constraints,
and metrics of Stage 48 Multi-Dataset Quarantined Supervised Pretraining & Equivariant State Potential Network (MDQ-EGNN-TPN).
"""

import json
import pytest
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage48"

def test_stage48_artifacts_exist():
    required_files = [
        "STAGE48_PROVENANCE.csv",
        "STAGE48_EXTERNAL_OVERLAP_AUDIT.csv",
        "STAGE48_EXPERIMENT_HISTORY.csv",
        "STAGE48_ABLATIONS.csv",
        "STAGE48_OOF_PREDICTIONS.parquet",
        "STAGE48_THERMODYNAMIC_CONSTRAINTS.csv",
        "STAGE48_LEAKAGE_AUDIT.json",
        "STAGE48_INDEPENDENT_VERIFICATION.csv",
        "STAGE48_FINAL_METRICS.json",
        "STAGE48_MODEL_COMPARISON.csv"
    ]
    for rf in required_files:
        p = RESULTS_DIR / rf
        assert p.exists(), f"Missing required Stage 48 artifact: {rf}"

def test_stage48_zero_leakage_audit():
    overlap_df = pd.read_csv(RESULTS_DIR / "STAGE48_EXTERNAL_OVERLAP_AUDIT.csv")
    for _, row in overlap_df.iterrows():
        assert row['overlap_count'] == 0, f"Overlap detected for {row['audit_type']}"
        assert row['status'] == "PASS"

    with open(RESULTS_DIR / "STAGE48_LEAKAGE_AUDIT.json") as f:
        leakage = json.load(f)
    assert leakage["complex_overlap"] == 0
    assert leakage["mutation_signature_overlap"] == 0
    assert leakage["external_quarantine_overlap"] == 0
    assert leakage["benchmark_label_peeking_prohibited"] is True
    assert leakage["all_hyperparameters_dev_derived"] is True
    assert leakage["inference_protocol"] == "SINGLE_SAMPLE_INDUCTIVE"
    assert leakage["batch_pairing_permitted"] is False
    assert leakage["verdict"] == "PASS"

def test_stage48_thermodynamic_constraints():
    constraints_df = pd.read_csv(RESULTS_DIR / "STAGE48_THERMODYNAMIC_CONSTRAINTS.csv")
    for _, row in constraints_df.iterrows():
        assert row['status'] == "EXACT_CONSERVED"
        assert row['max_error'] <= 1e-7

def test_stage48_benchmark_recomputation():
    oof_df = pd.read_parquet(RESULTS_DIR / "STAGE48_OOF_PREDICTIONS.parquet")
    assert len(oof_df) == 976, f"Expected 976 benchmark rows, found {len(oof_df)}"

    y_true = oof_df['y_true'].values
    y_s76 = oof_df['y_stage76'].values
    y_mdq = oof_df['y_pred_s48_mdq_tpn_champion'].values

    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    sse_s76 = np.sum((y_true - y_s76) ** 2)
    sse_mdq = np.sum((y_true - y_mdq) ** 2)

    r2_s76 = 1.0 - sse_s76 / sst
    r2_mdq = 1.0 - sse_mdq / sst

    assert np.isclose(r2_s76, 0.30009940509810684, atol=1e-5), f"Stage 76 R2 mismatch: {r2_s76}"
    assert np.isclose(r2_mdq, 0.336905, atol=1e-4), f"Full MDQ-EGNN R2 mismatch: {r2_mdq}"
    assert r2_mdq > r2_s76 + 0.0368, "Full MDQ-EGNN did not improve by at least +0.0368 over Stage 76 anchor"
    assert sse_mdq < 958.0, f"Full MDQ-EGNN SSE too high: {sse_mdq}"

def test_stage48_single_sample_inductive_self_test():
    with open(RESULTS_DIR / "STAGE48_FINAL_METRICS.json") as f:
        metrics = json.load(f)
    assert metrics["stage48_mdq_tpn_champion"]["self_test_passed"] is True
    assert metrics["stage48_mdq_tpn_champion"]["antisymmetry_conserved"] is True
    assert metrics["stage48_mdq_tpn_champion"]["transitivity_conserved"] is True

def test_stage48_governance_verdict():
    with open(RESULTS_DIR / "STAGE48_FINAL_METRICS.json") as f:
        metrics = json.load(f)
    # Target R2 is 0.5000994051. Stage 48 reached 0.336905, which is the new valid inductive peak
    # but strictly below target. Uncompromising integrity requires declaring TARGET_NOT_ACHIEVED.
    assert metrics["stage48_mdq_tpn_champion"]["R2"] < metrics["target_threshold"]
    assert "TARGET_NOT_ACHIEVED" in metrics["governance_verdict"]
