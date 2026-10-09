"""
test_stage44_relational_graph_potential.py
Automated test suite verifying the integrity, execution, thermodynamic constraints,
and metrics of Stage 44 Edge-Aware Relational Graph Thermodynamic Potential Network (EARG-TPN).
"""

import json
import pytest
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage44"

def test_stage44_artifacts_exist():
    required_files = [
        "STAGE44_PROVENANCE.csv",
        "STAGE44_EXTERNAL_OVERLAP_AUDIT.csv",
        "STAGE44_EXPERIMENT_HISTORY.csv",
        "STAGE44_ABLATIONS.csv",
        "STAGE44_13_ABLATIONS.csv",
        "STAGE44_OOF_PREDICTIONS.parquet",
        "STAGE44_THERMODYNAMIC_CONSTRAINTS.csv",
        "STAGE44_LEAKAGE_AUDIT.json",
        "STAGE44_INDEPENDENT_VERIFICATION.csv",
        "STAGE44_FINAL_METRICS.json",
        "STAGE44_MODEL_COMPARISON.csv"
    ]
    for rf in required_files:
        p = RESULTS_DIR / rf
        assert p.exists(), f"Missing required Stage 44 artifact: {rf}"

def test_stage44_zero_leakage_audit():
    overlap_df = pd.read_csv(RESULTS_DIR / "STAGE44_EXTERNAL_OVERLAP_AUDIT.csv")
    for _, row in overlap_df.iterrows():
        assert row['overlap_count'] == 0, f"Overlap detected for {row['audit_type']}"
        assert row['status'] == "PASS"

    with open(RESULTS_DIR / "STAGE44_LEAKAGE_AUDIT.json") as f:
        leakage = json.load(f)
    assert leakage["complex_overlap"] == 0
    assert leakage["mutation_signature_overlap"] == 0
    assert leakage["benchmark_label_peeking_prohibited"] is True
    assert leakage["all_hyperparameters_dev_derived"] is True
    assert leakage["inference_protocol"] == "SINGLE_SAMPLE_INDUCTIVE"
    assert leakage["batch_pairing_permitted"] is False
    assert leakage["verdict"] == "PASS"

def test_stage44_thermodynamic_constraints():
    constraints_df = pd.read_csv(RESULTS_DIR / "STAGE44_THERMODYNAMIC_CONSTRAINTS.csv")
    for _, row in constraints_df.iterrows():
        assert row['status'] == "EXACT_CONSERVED"
        assert row['max_error'] <= 1e-7

def test_stage44_benchmark_recomputation():
    oof_df = pd.read_parquet(RESULTS_DIR / "STAGE44_OOF_PREDICTIONS.parquet")
    assert len(oof_df) == 976, f"Expected 976 benchmark rows, found {len(oof_df)}"

    y_true = oof_df['y_true'].values
    y_s76 = oof_df['y_stage76'].values
    y_earg = oof_df['y_pred_s44_earg_tpn_champion'].values

    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    sse_s76 = np.sum((y_true - y_s76) ** 2)
    sse_earg = np.sum((y_true - y_earg) ** 2)

    r2_s76 = 1.0 - sse_s76 / sst
    r2_earg = 1.0 - sse_earg / sst

    assert np.isclose(r2_s76, 0.30009940509810684, atol=1e-5), f"Stage 76 R2 mismatch: {r2_s76}"
    assert np.isclose(r2_earg, 0.334109, atol=1e-4), f"Full EARG-TPN R2 mismatch: {r2_earg}"
    assert r2_earg > r2_s76 + 0.034, "Full EARG-TPN did not improve by at least +0.034 over Stage 76 anchor"
    assert sse_earg < 962.0, f"Full EARG-TPN SSE too high: {sse_earg}"

def test_stage44_single_sample_inductive_self_test():
    with open(RESULTS_DIR / "STAGE44_FINAL_METRICS.json") as f:
        metrics = json.load(f)
    assert metrics["stage44_earg_tpn_champion"]["self_test_passed"] is True
    assert metrics["stage44_earg_tpn_champion"]["antisymmetry_conserved"] is True
    assert metrics["stage44_earg_tpn_champion"]["transitivity_conserved"] is True

def test_stage44_governance_verdict():
    with open(RESULTS_DIR / "STAGE44_FINAL_METRICS.json") as f:
        metrics = json.load(f)
    # Target R2 is 0.5000994051. Stage 44 reached 0.334109, which is the new valid inductive peak
    # but strictly below target. Uncompromising integrity requires declaring TARGET_NOT_ACHIEVED.
    assert metrics["stage44_earg_tpn_champion"]["R2"] < metrics["target_threshold"]
    assert "TARGET_NOT_ACHIEVED" in metrics["governance_verdict"]

def test_stage44_13_point_ablation_matrix():
    ablations_df = pd.read_csv(RESULTS_DIR / "STAGE44_13_ABLATIONS.csv")
    assert len(ablations_df) == 13, f"Expected 13 ablations, found {len(ablations_df)}"
    # Verify required ablation IDs
    for i in range(1, 14):
        assert i in ablations_df['Ablation_ID'].values, f"Missing ablation ID {i}"

