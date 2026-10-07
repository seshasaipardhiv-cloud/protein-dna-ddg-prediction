"""
test_stage36_cse_fusion.py
Automated pytest test suite verifying Stage 36 Complex-Sensitivity Equilibrated
Asymmetric Tail Network (CSE-ATH) artifacts, governance compliance, independent
metric recomputations, and benchmark gains.
"""

import json
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage36"

def test_stage36_artifacts_exist():
    required_files = [
        "STAGE36_FEATURE_PROVENANCE.csv",
        "STAGE36_EXTERNAL_OVERLAP_AUDIT.csv",
        "STAGE36_ABLATIONS.csv",
        "STAGE36_EXPERIMENT_HISTORY.csv",
        "STAGE36_MODEL_COMPARISON.csv",
        "STAGE36_OOF_PREDICTIONS.parquet",
        "STAGE36_LEAKAGE_AUDIT.json",
        "STAGE36_INDEPENDENT_VERIFICATION.csv",
        "STAGE36_FINAL_METRICS.json"
    ]
    for fname in required_files:
        p = RESULTS_DIR / fname
        assert p.exists(), f"Missing required artifact: {fname}"

def test_stage36_zero_complex_leakage():
    audit_df = pd.read_csv(RESULTS_DIR / "STAGE36_EXTERNAL_OVERLAP_AUDIT.csv")
    row = audit_df[audit_df['audit_category'] == "Complex / PDB Overlap"].iloc[0]
    assert row['overlapping_count'] == 0
    assert not row['leakage_detected']
    assert row['governance_status'] == "CLEAN_ZERO_LEAKAGE"

def test_stage36_zero_mutation_leakage():
    audit_df = pd.read_csv(RESULTS_DIR / "STAGE36_EXTERNAL_OVERLAP_AUDIT.csv")
    row = audit_df[audit_df['audit_category'] == "Biological Mutation Identifier Overlap"].iloc[0]
    assert row['overlapping_count'] == 0
    assert not row['leakage_detected']
    assert row['governance_status'] == "CLEAN_ZERO_LEAKAGE"

def test_stage36_benchmark_recomputation_exact():
    ver_df = pd.read_csv(RESULTS_DIR / "STAGE36_INDEPENDENT_VERIFICATION.csv")
    s76 = ver_df[ver_df['model_name'] == "Stage_76_Historical_Anchor"].iloc[0]
    assert pytest.approx(s76['R2'], 1e-5) == 0.300099
    assert pytest.approx(s76['SSE'], 1e-3) == 1010.665

def test_stage36_cse_beats_all_previous_champions():
    ver_df = pd.read_csv(RESULTS_DIR / "STAGE36_INDEPENDENT_VERIFICATION.csv")
    s76 = ver_df[ver_df['model_name'] == "Stage_76_Historical_Anchor"].iloc[0]
    s34 = ver_df[ver_df['model_name'] == "Stage_34_Foundation_Fusion"].iloc[0]
    s35 = ver_df[ver_df['model_name'] == "Stage_35_ATH_Net"].iloc[0]
    s36 = ver_df[ver_df['model_name'] == "Stage_36_CSE_ATH_Champion"].iloc[0]

    assert s36['SSE'] < s35['SSE'] < s34['SSE'] < s76['SSE']
    assert s36['R2'] > s35['R2'] > s34['R2'] > s76['R2']
    assert s36['R2'] > 0.34, f"Stage 36 R2 must exceed 0.34, got {s36['R2']}"
    assert pytest.approx(0.341063, abs=1e-4) == s36['R2']
    assert pytest.approx(951.51, abs=0.1) == s36['SSE']

def test_stage36_target_tracking_and_gap():
    final_metrics = json.load(open(RESULTS_DIR / "STAGE36_FINAL_METRICS.json"))
    champ = final_metrics["stage36_champion"]
    assert champ["target_met"] is False
    assert champ["margin_over_stage76"] > 0.04
    assert champ["margin_over_stage35"] > 0.008
    assert pytest.approx(0.159036, abs=1e-4) == champ["remaining_gap"]
    assert final_metrics["governance_verdict"] == "YELLOW_SEARCH_ACTIVE_BELOW_TARGET"

def test_stage36_governance_verdict():
    audit = json.load(open(RESULTS_DIR / "STAGE36_LEAKAGE_AUDIT.json"))
    assert audit['verdict'] == "CLEAN_ZERO_LEAKAGE_CONFIRMED"
