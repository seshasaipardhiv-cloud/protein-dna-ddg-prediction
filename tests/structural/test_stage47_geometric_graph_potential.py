"""
test_stage47_geometric_graph_potential.py
Automated test suite verifying the integrity, execution, thermodynamic constraints,
and metrics of Stage 47 Equivariant Geometric Graph Potential Network (EGNN-TPN).
"""

import json
import pytest
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage47"

def test_stage47_artifacts_exist():
    required_files = [
        "STAGE47_PROVENANCE.csv",
        "STAGE47_EXTERNAL_OVERLAP_AUDIT.csv",
        "STAGE47_EXPERIMENT_HISTORY.csv",
        "STAGE47_ABLATIONS.csv",
        "STAGE47_OOF_PREDICTIONS.parquet",
        "STAGE47_THERMODYNAMIC_CONSTRAINTS.csv",
        "STAGE47_LEAKAGE_AUDIT.json",
        "STAGE47_INDEPENDENT_VERIFICATION.csv",
        "STAGE47_FINAL_METRICS.json",
        "STAGE47_MODEL_COMPARISON.csv"
    ]
    for rf in required_files:
        p = RESULTS_DIR / rf
        assert p.exists(), f"Missing required Stage 47 artifact: {rf}"

def test_stage47_zero_leakage_audit():
    overlap_df = pd.read_csv(RESULTS_DIR / "STAGE47_EXTERNAL_OVERLAP_AUDIT.csv")
    for _, row in overlap_df.iterrows():
        assert row['overlap_count'] == 0, f"Overlap detected for {row['audit_type']}"
        assert row['status'] == "PASS"

    with open(RESULTS_DIR / "STAGE47_LEAKAGE_AUDIT.json") as f:
        leakage = json.load(f)
    assert leakage["complex_overlap"] == 0
    assert leakage["mutation_signature_overlap"] == 0
    assert leakage["benchmark_label_peeking_prohibited"] is True
    assert leakage["all_hyperparameters_dev_derived"] is True
    assert leakage["inference_protocol"] == "SINGLE_SAMPLE_INDUCTIVE"
    assert leakage["batch_pairing_permitted"] is False
    assert leakage["verdict"] == "PASS"

def test_stage47_thermodynamic_constraints():
    constraints_df = pd.read_csv(RESULTS_DIR / "STAGE47_THERMODYNAMIC_CONSTRAINTS.csv")
    for _, row in constraints_df.iterrows():
        assert row['status'] == "EXACT_CONSERVED"
        assert row['max_error'] <= 1e-7

def test_stage47_benchmark_recomputation():
    oof_df = pd.read_parquet(RESULTS_DIR / "STAGE47_OOF_PREDICTIONS.parquet")
    assert len(oof_df) == 976, f"Expected 976 benchmark rows, found {len(oof_df)}"

    y_true = oof_df['y_true'].values
    y_s76 = oof_df['y_stage76'].values
    y_egnn = oof_df['y_pred_s47_egnn_tpn_champion'].values

    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    sse_s76 = np.sum((y_true - y_s76) ** 2)
    sse_egnn = np.sum((y_true - y_egnn) ** 2)

    r2_s76 = 1.0 - sse_s76 / sst
    r2_egnn = 1.0 - sse_egnn / sst

    assert np.isclose(r2_s76, 0.30009940509810684, atol=1e-5), f"Stage 76 R2 mismatch: {r2_s76}"
    assert np.isclose(r2_egnn, 0.336863, atol=1e-4), f"Full EGNN-TPN R2 mismatch: {r2_egnn}"
    assert r2_egnn > r2_s76 + 0.036, "Full EGNN-TPN did not improve by at least +0.036 over Stage 76 anchor"
    assert sse_egnn < 958.0, f"Full EGNN-TPN SSE too high: {sse_egnn}"

def test_stage47_single_sample_inductive_self_test():
    with open(RESULTS_DIR / "STAGE47_FINAL_METRICS.json") as f:
        metrics = json.load(f)
    assert metrics["stage47_egnn_tpn_champion"]["self_test_passed"] is True
    assert metrics["stage47_egnn_tpn_champion"]["antisymmetry_conserved"] is True
    assert metrics["stage47_egnn_tpn_champion"]["transitivity_conserved"] is True

def test_stage47_governance_verdict():
    with open(RESULTS_DIR / "STAGE47_FINAL_METRICS.json") as f:
        metrics = json.load(f)
    # Target R2 is 0.5000994051. Stage 47 reached 0.336863, which is the new valid inductive peak
    # but strictly below target. Uncompromising integrity requires declaring TARGET_NOT_ACHIEVED.
    assert metrics["stage47_egnn_tpn_champion"]["R2"] < metrics["target_threshold"]
    assert "TARGET_NOT_ACHIEVED" in metrics["governance_verdict"]
