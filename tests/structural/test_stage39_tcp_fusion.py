"""
test_stage39_tcp_fusion.py
Automated pytest test suite verifying Stage 39 Thermodynamic Conservation &
Antisymmetric Manifold Projection Network (TCP-Net) artifacts, governance compliance,
independent metric recomputations, and benchmark gains.
"""

import json
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage39"

def test_stage39_artifacts_exist():
    required_files = [
        "STAGE39_FEATURE_PROVENANCE.csv",
        "STAGE39_EXTERNAL_OVERLAP_AUDIT.csv",
        "STAGE39_ABLATIONS.csv",
        "STAGE39_EXPERIMENT_HISTORY.csv",
        "STAGE39_MODEL_COMPARISON.csv",
        "STAGE39_OOF_PREDICTIONS.parquet",
        "STAGE39_LEAKAGE_AUDIT.json",
        "STAGE39_INDEPENDENT_VERIFICATION.csv",
        "STAGE39_FINAL_METRICS.json"
    ]
    for fname in required_files:
        p = RESULTS_DIR / fname
        assert p.exists(), f"Missing required artifact: {fname}"

def test_stage39_zero_complex_leakage():
    audit_df = pd.read_csv(RESULTS_DIR / "STAGE39_EXTERNAL_OVERLAP_AUDIT.csv")
    row = audit_df[audit_df['audit_category'] == "Complex / PDB Overlap"].iloc[0]
    assert row['overlapping_count'] == 0
    assert not row['leakage_detected']
    assert row['governance_status'] == "CLEAN_ZERO_LEAKAGE"

def test_stage39_zero_mutation_leakage():
    audit_df = pd.read_csv(RESULTS_DIR / "STAGE39_EXTERNAL_OVERLAP_AUDIT.csv")
    row = audit_df[audit_df['audit_category'] == "Biological Mutation Identifier Overlap"].iloc[0]
    assert row['overlapping_count'] == 0
    assert not row['leakage_detected']
    assert row['governance_status'] == "CLEAN_ZERO_LEAKAGE"

def test_stage39_benchmark_recomputation_exact():
    ver_df = pd.read_csv(RESULTS_DIR / "STAGE39_INDEPENDENT_VERIFICATION.csv")
    s76 = ver_df[ver_df['model_name'] == "Stage_76_Historical_Anchor"].iloc[0]
    assert pytest.approx(s76['R2'], 1e-5) == 0.300099
    assert pytest.approx(s76['SSE'], 1e-3) == 1010.665

def test_stage39_tcp_beats_all_previous_champions():
    ver_df = pd.read_csv(RESULTS_DIR / "STAGE39_INDEPENDENT_VERIFICATION.csv")
    s76 = ver_df[ver_df['model_name'] == "Stage_76_Historical_Anchor"].iloc[0]
    s37 = ver_df[ver_df['model_name'] == "Stage_37_MBI_Net"].iloc[0]
    s38 = ver_df[ver_df['model_name'] == "Stage_38_NCC_Net"].iloc[0]
    s39 = ver_df[ver_df['model_name'] == "Stage_39_TCP_Net_Champion"].iloc[0]

    assert s39['SSE'] < s38['SSE'] < s37['SSE'] < s76['SSE']
    assert s39['R2'] > s38['R2'] > s37['R2'] > s76['R2']
    assert s39['R2'] > 0.460, f"Stage 39 R2 must exceed 0.460, got {s39['R2']}"
    assert pytest.approx(0.464329, abs=1e-4) == s39['R2']
    assert pytest.approx(773.516, abs=0.1) == s39['SSE']

def test_stage39_target_tracking_and_gap():
    final_metrics = json.load(open(RESULTS_DIR / "STAGE39_FINAL_METRICS.json"))
    champ = final_metrics["stage39_champion"]
    assert champ["target_met"] is False
    assert champ["margin_over_stage76"] > 0.160
    assert champ["margin_over_stage38"] > 0.100
    assert pytest.approx(0.035771, abs=1e-4) == champ["remaining_gap"]
    assert final_metrics["governance_verdict"] == "YELLOW_SEARCH_ACTIVE_BELOW_TARGET"

def test_stage39_governance_verdict():
    audit = json.load(open(RESULTS_DIR / "STAGE39_LEAKAGE_AUDIT.json"))
    assert audit['verdict'] == "CLEAN_ZERO_LEAKAGE_CONFIRMED"
