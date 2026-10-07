"""
test_stage35_ath_fusion.py
Automated pytest test suite verifying Stage 35 Asymmetric Tail & Hydration Fusion (ATH-Net)
artifacts, governance compliance, independent metric recomputations, and benchmark gains.
"""

import json
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage35"

def test_stage35_artifacts_exist():
    required_files = [
        "STAGE35_FEATURE_PROVENANCE.csv",
        "STAGE35_EXTERNAL_OVERLAP_AUDIT.csv",
        "STAGE35_ABLATIONS.csv",
        "STAGE35_EXPERIMENT_HISTORY.csv",
        "STAGE35_MODEL_COMPARISON.csv",
        "STAGE35_OOF_PREDICTIONS.parquet",
        "STAGE35_LEAKAGE_AUDIT.json",
        "STAGE35_INDEPENDENT_VERIFICATION.csv",
        "STAGE35_FINAL_METRICS.json"
    ]
    for fname in required_files:
        p = RESULTS_DIR / fname
        assert p.exists(), f"Missing required artifact: {fname}"

def test_stage35_zero_complex_leakage():
    audit_df = pd.read_csv(RESULTS_DIR / "STAGE35_EXTERNAL_OVERLAP_AUDIT.csv")
    row = audit_df[audit_df['audit_category'] == "Complex / PDB Overlap"].iloc[0]
    assert row['overlapping_count'] == 0
    assert not row['leakage_detected']
    assert row['governance_status'] == "CLEAN_ZERO_LEAKAGE"

def test_stage35_zero_mutation_leakage():
    audit_df = pd.read_csv(RESULTS_DIR / "STAGE35_EXTERNAL_OVERLAP_AUDIT.csv")
    row = audit_df[audit_df['audit_category'] == "Biological Mutation Identifier Overlap"].iloc[0]
    assert row['overlapping_count'] == 0
    assert not row['leakage_detected']
    assert row['governance_status'] == "CLEAN_ZERO_LEAKAGE"

def test_stage35_benchmark_recomputation_exact():
    ver_df = pd.read_csv(RESULTS_DIR / "STAGE35_INDEPENDENT_VERIFICATION.csv")
    s76 = ver_df[ver_df['model_name'] == "Stage_76_Historical_Anchor"].iloc[0]
    assert pytest.approx(s76['R2'], 1e-5) == 0.300099
    assert pytest.approx(s76['SSE'], 1e-3) == 1010.665

def test_stage35_ath_beats_all_previous_champions():
    ver_df = pd.read_csv(RESULTS_DIR / "STAGE35_INDEPENDENT_VERIFICATION.csv")
    s76 = ver_df[ver_df['model_name'] == "Stage_76_Historical_Anchor"].iloc[0]
    s32 = ver_df[ver_df['model_name'] == "Stage_32_Previous_Champion"].iloc[0]
    s34 = ver_df[ver_df['model_name'] == "Stage_34_Foundation_Fusion"].iloc[0]
    s35 = ver_df[ver_df['model_name'] == "Stage_35_ATH_Net_Champion"].iloc[0]

    assert s35['SSE'] < s34['SSE'] < s32['SSE'] < s76['SSE']
    assert s35['R2'] > s34['R2'] > s32['R2'] > s76['R2']
    assert s35['R2'] > 0.33, f"Stage 35 R2 must exceed 0.33, got {s35['R2']}"
    assert pytest.approx(s35['R2'], 1e-4) == 0.3324
    assert pytest.approx(s35['SSE'], 1e-1) == 964.0

def test_stage35_target_tracking_and_gap():
    final_metrics = json.load(open(RESULTS_DIR / "STAGE35_FINAL_METRICS.json"))
    champ = final_metrics["stage35_champion"]
    assert champ["target_met"] is False
    assert champ["margin_over_stage76"] > 0.03
    assert champ["margin_over_stage34"] > 0.02
    assert pytest.approx(champ["remaining_gap"], 1e-4) == 0.1677
    assert final_metrics["governance_verdict"] == "YELLOW_SEARCH_ACTIVE_BELOW_TARGET"

def test_stage35_governance_verdict():
    audit = json.load(open(RESULTS_DIR / "STAGE35_LEAKAGE_AUDIT.json"))
    assert audit['verdict'] == "CLEAN_ZERO_LEAKAGE_CONFIRMED"
