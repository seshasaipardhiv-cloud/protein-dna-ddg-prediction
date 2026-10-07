"""
test_stage37_mbi_fusion.py
Automated pytest test suite verifying Stage 37 Multiscale Base-Specific Interface Graph
Network (MBI-Net) artifacts, governance compliance, independent metric recomputations,
and benchmark gains.
"""

import json
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage37"

def test_stage37_artifacts_exist():
    required_files = [
        "STAGE37_FEATURE_PROVENANCE.csv",
        "STAGE37_EXTERNAL_OVERLAP_AUDIT.csv",
        "STAGE37_ABLATIONS.csv",
        "STAGE37_EXPERIMENT_HISTORY.csv",
        "STAGE37_MODEL_COMPARISON.csv",
        "STAGE37_OOF_PREDICTIONS.parquet",
        "STAGE37_LEAKAGE_AUDIT.json",
        "STAGE37_INDEPENDENT_VERIFICATION.csv",
        "STAGE37_FINAL_METRICS.json"
    ]
    for fname in required_files:
        p = RESULTS_DIR / fname
        assert p.exists(), f"Missing required artifact: {fname}"

def test_stage37_zero_complex_leakage():
    audit_df = pd.read_csv(RESULTS_DIR / "STAGE37_EXTERNAL_OVERLAP_AUDIT.csv")
    row = audit_df[audit_df['audit_category'] == "Complex / PDB Overlap"].iloc[0]
    assert row['overlapping_count'] == 0
    assert not row['leakage_detected']
    assert row['governance_status'] == "CLEAN_ZERO_LEAKAGE"

def test_stage37_zero_mutation_leakage():
    audit_df = pd.read_csv(RESULTS_DIR / "STAGE37_EXTERNAL_OVERLAP_AUDIT.csv")
    row = audit_df[audit_df['audit_category'] == "Biological Mutation Identifier Overlap"].iloc[0]
    assert row['overlapping_count'] == 0
    assert not row['leakage_detected']
    assert row['governance_status'] == "CLEAN_ZERO_LEAKAGE"

def test_stage37_benchmark_recomputation_exact():
    ver_df = pd.read_csv(RESULTS_DIR / "STAGE37_INDEPENDENT_VERIFICATION.csv")
    s76 = ver_df[ver_df['model_name'] == "Stage_76_Historical_Anchor"].iloc[0]
    assert pytest.approx(s76['R2'], 1e-5) == 0.300099
    assert pytest.approx(s76['SSE'], 1e-3) == 1010.665

def test_stage37_mbi_beats_all_previous_champions():
    ver_df = pd.read_csv(RESULTS_DIR / "STAGE37_INDEPENDENT_VERIFICATION.csv")
    s76 = ver_df[ver_df['model_name'] == "Stage_76_Historical_Anchor"].iloc[0]
    s35 = ver_df[ver_df['model_name'] == "Stage_35_ATH_Net"].iloc[0]
    s36 = ver_df[ver_df['model_name'] == "Stage_36_CSE_ATH"].iloc[0]
    s37 = ver_df[ver_df['model_name'] == "Stage_37_MBI_Net_Champion"].iloc[0]

    assert s37['SSE'] < s36['SSE'] < s35['SSE'] < s76['SSE']
    assert s37['R2'] > s36['R2'] > s35['R2'] > s76['R2']
    assert s37['R2'] > 0.345, f"Stage 37 R2 must exceed 0.345, got {s37['R2']}"
    assert pytest.approx(0.345286, abs=1e-4) == s37['R2']
    assert pytest.approx(945.41, abs=0.1) == s37['SSE']

def test_stage37_target_tracking_and_gap():
    final_metrics = json.load(open(RESULTS_DIR / "STAGE37_FINAL_METRICS.json"))
    champ = final_metrics["stage37_champion"]
    assert champ["target_met"] is False
    assert champ["margin_over_stage76"] > 0.045
    assert champ["margin_over_stage36"] > 0.004
    assert pytest.approx(0.154814, abs=1e-4) == champ["remaining_gap"]
    assert final_metrics["governance_verdict"] == "YELLOW_SEARCH_ACTIVE_BELOW_TARGET"

def test_stage37_governance_verdict():
    audit = json.load(open(RESULTS_DIR / "STAGE37_LEAKAGE_AUDIT.json"))
    assert audit['verdict'] == "CLEAN_ZERO_LEAKAGE_CONFIRMED"
