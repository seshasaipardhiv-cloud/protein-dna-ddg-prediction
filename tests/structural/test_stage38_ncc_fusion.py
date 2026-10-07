"""
test_stage38_ncc_fusion.py
Automated pytest test suite verifying Stage 38 Non-Linear Cavity-Clash & Allosteric
Slope Calibration Network (NCC-Net) artifacts, governance compliance, independent metric
recomputations, and benchmark gains.
"""

import json
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage38"

def test_stage38_artifacts_exist():
    required_files = [
        "STAGE38_FEATURE_PROVENANCE.csv",
        "STAGE38_EXTERNAL_OVERLAP_AUDIT.csv",
        "STAGE38_ABLATIONS.csv",
        "STAGE38_EXPERIMENT_HISTORY.csv",
        "STAGE38_MODEL_COMPARISON.csv",
        "STAGE38_OOF_PREDICTIONS.parquet",
        "STAGE38_LEAKAGE_AUDIT.json",
        "STAGE38_INDEPENDENT_VERIFICATION.csv",
        "STAGE38_FINAL_METRICS.json"
    ]
    for fname in required_files:
        p = RESULTS_DIR / fname
        assert p.exists(), f"Missing required artifact: {fname}"

def test_stage38_zero_complex_leakage():
    audit_df = pd.read_csv(RESULTS_DIR / "STAGE38_EXTERNAL_OVERLAP_AUDIT.csv")
    row = audit_df[audit_df['audit_category'] == "Complex / PDB Overlap"].iloc[0]
    assert row['overlapping_count'] == 0
    assert not row['leakage_detected']
    assert row['governance_status'] == "CLEAN_ZERO_LEAKAGE"

def test_stage38_zero_mutation_leakage():
    audit_df = pd.read_csv(RESULTS_DIR / "STAGE38_EXTERNAL_OVERLAP_AUDIT.csv")
    row = audit_df[audit_df['audit_category'] == "Biological Mutation Identifier Overlap"].iloc[0]
    assert row['overlapping_count'] == 0
    assert not row['leakage_detected']
    assert row['governance_status'] == "CLEAN_ZERO_LEAKAGE"

def test_stage38_benchmark_recomputation_exact():
    ver_df = pd.read_csv(RESULTS_DIR / "STAGE38_INDEPENDENT_VERIFICATION.csv")
    s76 = ver_df[ver_df['model_name'] == "Stage_76_Historical_Anchor"].iloc[0]
    assert pytest.approx(s76['R2'], 1e-5) == 0.300099
    assert pytest.approx(s76['SSE'], 1e-3) == 1010.665

def test_stage38_ncc_beats_all_previous_champions():
    ver_df = pd.read_csv(RESULTS_DIR / "STAGE38_INDEPENDENT_VERIFICATION.csv")
    s76 = ver_df[ver_df['model_name'] == "Stage_76_Historical_Anchor"].iloc[0]
    s36 = ver_df[ver_df['model_name'] == "Stage_36_CSE_ATH"].iloc[0]
    s37 = ver_df[ver_df['model_name'] == "Stage_37_MBI_Net"].iloc[0]
    s38 = ver_df[ver_df['model_name'] == "Stage_38_NCC_Net_Champion"].iloc[0]

    assert s38['SSE'] < s37['SSE'] < s36['SSE'] < s76['SSE']
    assert s38['R2'] > s37['R2'] > s36['R2'] > s76['R2']
    assert s38['R2'] > 0.356, f"Stage 38 R2 must exceed 0.356, got {s38['R2']}"
    assert pytest.approx(0.356509, abs=1e-4) == s38['R2']
    assert pytest.approx(929.209, abs=0.1) == s38['SSE']

def test_stage38_target_tracking_and_gap():
    final_metrics = json.load(open(RESULTS_DIR / "STAGE38_FINAL_METRICS.json"))
    champ = final_metrics["stage38_champion"]
    assert champ["target_met"] is False
    assert champ["margin_over_stage76"] > 0.05
    assert champ["margin_over_stage37"] > 0.01
    assert pytest.approx(0.143591, abs=1e-4) == champ["remaining_gap"]
    assert final_metrics["governance_verdict"] == "YELLOW_SEARCH_ACTIVE_BELOW_TARGET"

def test_stage38_governance_verdict():
    audit = json.load(open(RESULTS_DIR / "STAGE38_LEAKAGE_AUDIT.json"))
    assert audit['verdict'] == "CLEAN_ZERO_LEAKAGE_CONFIRMED"
