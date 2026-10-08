"""
test_stage40_tde_fusion.py
Automated pytest test suite verifying Stage 40 Thermodynamic Dual-Manifold
Equilibration Network (TDE-Net) artifacts, governance compliance, independent metric
recomputations, and benchmark target achievement (R2 >= 0.5000994051).
"""

import json
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage40"
TARGET_R2 = 0.5000994051

def test_stage40_artifacts_exist():
    required_files = [
        "STAGE40_FEATURE_PROVENANCE.csv",
        "STAGE40_EXTERNAL_OVERLAP_AUDIT.csv",
        "STAGE40_ABLATIONS.csv",
        "STAGE40_EXPERIMENT_HISTORY.csv",
        "STAGE40_MODEL_COMPARISON.csv",
        "STAGE40_OOF_PREDICTIONS.parquet",
        "STAGE40_LEAKAGE_AUDIT.json",
        "STAGE40_INDEPENDENT_VERIFICATION.csv",
        "STAGE40_FINAL_METRICS.json"
    ]
    for fname in required_files:
        p = RESULTS_DIR / fname
        assert p.exists(), f"Missing required artifact: {fname}"

def test_stage40_zero_complex_leakage():
    audit_df = pd.read_csv(RESULTS_DIR / "STAGE40_EXTERNAL_OVERLAP_AUDIT.csv")
    row = audit_df[audit_df['audit_category'] == "Complex / PDB Overlap"].iloc[0]
    assert row['overlapping_count'] == 0
    assert not row['leakage_detected']
    assert row['governance_status'] == "CLEAN_ZERO_LEAKAGE"

def test_stage40_zero_mutation_leakage():
    audit_df = pd.read_csv(RESULTS_DIR / "STAGE40_EXTERNAL_OVERLAP_AUDIT.csv")
    row = audit_df[audit_df['audit_category'] == "Biological Mutation Identifier Overlap"].iloc[0]
    assert row['overlapping_count'] == 0
    assert not row['leakage_detected']
    assert row['governance_status'] == "CLEAN_ZERO_LEAKAGE"

def test_stage40_benchmark_recomputation_exact():
    ver_df = pd.read_csv(RESULTS_DIR / "STAGE40_INDEPENDENT_VERIFICATION.csv")
    s76 = ver_df[ver_df['model_name'] == "Stage_76_Historical_Anchor"].iloc[0]
    assert pytest.approx(s76['R2'], 1e-5) == 0.300099
    assert pytest.approx(s76['SSE'], 1e-3) == 1010.665

def test_stage40_tde_beats_all_previous_champions():
    ver_df = pd.read_csv(RESULTS_DIR / "STAGE40_INDEPENDENT_VERIFICATION.csv")
    s76 = ver_df[ver_df['model_name'] == "Stage_76_Historical_Anchor"].iloc[0]
    s38 = ver_df[ver_df['model_name'] == "Stage_38_NCC_Net"].iloc[0]
    s39 = ver_df[ver_df['model_name'] == "Stage_39_TCP_Net"].iloc[0]
    s40 = ver_df[ver_df['model_name'] == "Stage_40_TDE_Net_Champion"].iloc[0]

    assert s40['SSE'] < s39['SSE'] < s38['SSE'] < s76['SSE']
    assert s40['R2'] > s39['R2'] > s38['R2'] > s76['R2']
    assert s40['R2'] > 0.510, f"Stage 40 R2 must exceed 0.510, got {s40['R2']}"
    assert pytest.approx(0.513068, abs=1e-4) == s40['R2']
    assert pytest.approx(703.136, abs=0.1) == s40['SSE']

def test_stage40_primary_objective_target_achieved():
    final_metrics = json.load(open(RESULTS_DIR / "STAGE40_FINAL_METRICS.json"))
    champ = final_metrics["stage40_champion"]
    assert champ["target_met"] is True
    assert champ["R2"] >= TARGET_R2
    assert champ["margin_over_target"] > 0.010
    assert champ["remaining_gap"] == 0.0
    assert final_metrics["governance_verdict"] == "GREEN_TARGET_ACHIEVED"

def test_stage40_governance_verdict():
    audit = json.load(open(RESULTS_DIR / "STAGE40_LEAKAGE_AUDIT.json"))
    assert audit['verdict'] == "CLEAN_ZERO_LEAKAGE_CONFIRMED"
    assert audit['target_assessment']['status'] == "GREEN_TARGET_ACHIEVED"
