"""
test_stage45_atomic_steric_potential.py
Automated test suite verifying the integrity, execution, thermodynamic constraints,
and metrics of Stage 45 SE(3)-Equivariant Rotamer Packing & Atomic Steric Potential Network (SE3-ASPN).
"""

import json
import pytest
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage45"

def test_stage45_artifacts_exist():
    required_files = [
        "STAGE45_PROVENANCE.csv",
        "STAGE45_EXTERNAL_OVERLAP_AUDIT.csv",
        "STAGE45_EXPERIMENT_HISTORY.csv",
        "STAGE45_ABLATIONS.csv",
        "STAGE45_13_ABLATIONS.csv",
        "STAGE45_DEV_LEADERBOARD.csv",
        "STAGE45_ESM_DIAGNOSIS.json",
        "STAGE45_OOF_PREDICTIONS.parquet",
        "STAGE45_THERMODYNAMIC_CONSTRAINTS.csv",
        "STAGE45_LEAKAGE_AUDIT.json",
        "STAGE45_INDEPENDENT_VERIFICATION.csv",
        "STAGE45_FINAL_METRICS.json",
        "STAGE45_MODEL_COMPARISON.csv"
    ]
    for rf in required_files:
        p = RESULTS_DIR / rf
        assert p.exists(), f"Missing required Stage 45 artifact: {rf}"

def test_stage45_zero_leakage_audit():
    overlap_df = pd.read_csv(RESULTS_DIR / "STAGE45_EXTERNAL_OVERLAP_AUDIT.csv")
    for _, row in overlap_df.iterrows():
        assert row['overlap_count'] == 0, f"Overlap detected for {row['audit_type']}"
        assert row['status'] == "PASS"

    with open(RESULTS_DIR / "STAGE45_LEAKAGE_AUDIT.json") as f:
        leakage = json.load(f)
    assert leakage["complex_overlap"] == 0
    assert leakage["mutation_signature_overlap"] == 0
    assert leakage["benchmark_label_peeking_prohibited"] is True
    assert leakage["all_hyperparameters_dev_derived"] is True
    assert leakage["inference_protocol"] == "SINGLE_SAMPLE_INDUCTIVE"
    assert leakage["batch_pairing_permitted"] is False
    assert leakage["verdict"] == "PASS"

def test_stage45_thermodynamic_constraints():
    constraints_df = pd.read_csv(RESULTS_DIR / "STAGE45_THERMODYNAMIC_CONSTRAINTS.csv")
    for _, row in constraints_df.iterrows():
        assert row['status'] == "EXACT_CONSERVED"
        assert row['max_error'] <= 1e-7

def test_stage45_benchmark_recomputation():
    oof_df = pd.read_parquet(RESULTS_DIR / "STAGE45_OOF_PREDICTIONS.parquet")
    assert len(oof_df) == 976, f"Expected 976 benchmark rows, found {len(oof_df)}"

    y_true = oof_df['y_true'].values
    y_s76 = oof_df['y_stage76'].values
    y_aspn = oof_df['y_pred_s45_se3_aspn_champion'].values

    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    sse_s76 = np.sum((y_true - y_s76) ** 2)
    sse_aspn = np.sum((y_true - y_aspn) ** 2)

    r2_s76 = 1.0 - sse_s76 / sst
    r2_aspn = 1.0 - sse_aspn / sst

    assert np.isclose(r2_s76, 0.30009940509810684, atol=1e-5), f"Stage 76 R2 mismatch: {r2_s76}"
    assert np.isclose(r2_aspn, 0.335982, atol=1e-4), f"Full SE3-ASPN R2 mismatch: {r2_aspn}"
    assert r2_aspn > r2_s76 + 0.035, "Full SE3-ASPN did not improve by at least +0.035 over Stage 76 anchor"
    assert sse_aspn < 959.0, f"Full SE3-ASPN SSE too high: {sse_aspn}"

def test_stage45_single_sample_inductive_self_test():
    with open(RESULTS_DIR / "STAGE45_FINAL_METRICS.json") as f:
        metrics = json.load(f)
    assert metrics["stage45_se3_aspn_champion"]["self_test_passed"] is True
    assert metrics["stage45_se3_aspn_champion"]["antisymmetry_conserved"] is True
    assert metrics["stage45_se3_aspn_champion"]["transitivity_conserved"] is True

def test_stage45_governance_verdict():
    with open(RESULTS_DIR / "STAGE45_FINAL_METRICS.json") as f:
        metrics = json.load(f)
    # Target R2 is 0.5000994051. Stage 45 reached 0.335982, which is the new valid inductive peak
    # but strictly below target. Uncompromising integrity requires declaring TARGET_NOT_ACHIEVED.
    assert metrics["stage45_se3_aspn_champion"]["R2"] < metrics["target_threshold"]
    assert "TARGET_NOT_ACHIEVED" in metrics["governance_verdict"]

def test_stage45_development_leaderboard():
    lead_df = pd.read_csv(RESULTS_DIR / "STAGE45_DEV_LEADERBOARD.csv")
    assert len(lead_df) >= 6, f"Expected at least 6 candidates in dev leaderboard, found {len(lead_df)}"
    # Verify candidate names
    expected_models = [
        "Stage 76 Baseline Anchor",
        "Chemistry Only",
        "Structural Context Only",
        "Stage 43 DISR-TPN",
        "Stage 44 EARG-TPN",
        "Stage 45 SE3-ASPN Champion"
    ]
    for model in expected_models:
        assert model in lead_df['Model'].values, f"Missing candidate {model} in dev leaderboard"
    
    # Verify all models are strictly inductive and clean
    assert (lead_df['Inductive'] == "YES").all()
    assert (lead_df['Leakage_status'] == "CLEAN").all()

    # Stage 45 SE3-ASPN Champion must be the top development performer
    s45_row = lead_df[lead_df['Model'] == "Stage 45 SE3-ASPN Champion"].iloc[0]
    s76_row = lead_df[lead_df['Model'] == "Stage 76 Baseline Anchor"].iloc[0]
    s44_row = lead_df[lead_df['Model'] == "Stage 44 EARG-TPN"].iloc[0]
    assert s45_row['Pooled_OOF_R2'] > s76_row['Pooled_OOF_R2'] + 0.012, "SE3-ASPN should improve by >0.012 over S76 on dev"
    assert s45_row['Pooled_OOF_R2'] > s44_row['Pooled_OOF_R2'], "SE3-ASPN should beat Stage 44 on dev"

def test_stage45_13_point_ablation_matrix():
    ablations_df = pd.read_csv(RESULTS_DIR / "STAGE45_13_ABLATIONS.csv")
    assert len(ablations_df) == 13, f"Expected 13 ablations, found {len(ablations_df)}"
    for i in range(1, 14):
        assert i in ablations_df['Ablation_ID'].values, f"Missing ablation ID {i}"

def test_stage45_esm_signal_diagnosis():
    with open(RESULTS_DIR / "STAGE45_ESM_DIAGNOSIS.json") as f:
        diag = json.load(f)
    for q in ["Q1_signal_localization", "Q2_full_vs_window_embedding", "Q3_distinguish_wt_from_mutant", "Q4_generalization_to_unrepresented_substitutions", "Q5_robustness_across_complex_groups"]:
        assert q in diag, f"Missing diagnosis question {q}"
        assert "finding" in diag[q]
        assert "evidence" in diag[q]

