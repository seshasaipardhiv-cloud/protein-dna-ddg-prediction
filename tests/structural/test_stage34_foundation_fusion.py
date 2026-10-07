"""
test_stage34_foundation_fusion.py
Automated pytest test suite verifying Stage 34 foundation-model fusion search,
leakage audits, metric independence, and governance verification.
"""

import json
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage34"

def test_stage34_artifacts_exist():
    required_files = [
        "STAGE34_FOUNDATION_PROVENANCE.csv",
        "STAGE34_EXTERNAL_OVERLAP_AUDIT.csv",
        "STAGE34_ABLATIONS.csv",
        "STAGE34_EXPERIMENT_HISTORY.csv",
        "STAGE34_MODEL_COMPARISON.csv",
        "STAGE34_OOF_PREDICTIONS.parquet",
        "STAGE34_LEAKAGE_AUDIT.json",
        "STAGE34_INDEPENDENT_VERIFICATION.csv",
        "STAGE34_FINAL_METRICS.json"
    ]
    for fname in required_files:
        p = RESULTS_DIR / fname
        assert p.exists(), f"Missing required artifact: {fname}"

def test_stage34_zero_complex_leakage():
    audit_df = pd.read_csv(RESULTS_DIR / "STAGE34_EXTERNAL_OVERLAP_AUDIT.csv")
    row = audit_df[audit_df['audit_category'] == "Complex / PDB Overlap"].iloc[0]
    assert row['overlapping_count'] == 0
    assert not row['leakage_detected']

def test_stage34_zero_mutation_leakage():
    audit_df = pd.read_csv(RESULTS_DIR / "STAGE34_EXTERNAL_OVERLAP_AUDIT.csv")
    row = audit_df[audit_df['audit_category'] == "Biological Mutation Identifier Overlap"].iloc[0]
    assert row['overlapping_count'] == 0
    assert not row['leakage_detected']

def test_stage34_benchmark_recomputation_exact():
    ver_df = pd.read_csv(RESULTS_DIR / "STAGE34_INDEPENDENT_VERIFICATION.csv")
    s76 = ver_df[ver_df['model_name'] == "Stage_76_Historical_Anchor"].iloc[0]
    assert pytest.approx(s76['R2'], 1e-5) == 0.300099
    assert pytest.approx(s76['SSE'], 1e-3) == 1010.665

def test_stage34_foundation_fusion_beats_stage32_and_stage76():
    ver_df = pd.read_csv(RESULTS_DIR / "STAGE34_INDEPENDENT_VERIFICATION.csv")
    s76 = ver_df[ver_df['model_name'] == "Stage_76_Historical_Anchor"].iloc[0]
    s32 = ver_df[ver_df['model_name'] == "Stage_32_Previous_Champion"].iloc[0]
    s34 = ver_df[ver_df['model_name'] == "Stage_34_Foundation_Fusion_Champion"].iloc[0]
    
    assert s34['SSE'] < s32['SSE'] < s76['SSE'], f"Stage 34 SSE ({s34['SSE']}) must beat Stage 32 ({s32['SSE']})"
    assert s34['R2'] > s32['R2'] > s76['R2'], f"Stage 34 R2 ({s34['R2']}) must beat Stage 32 ({s32['R2']})"
    assert s34['R2'] > 0.306, f"Stage 34 R2 must exceed 0.306, got {s34['R2']}"

def test_stage34_target_gap_audited():
    final_metrics = json.load(open(RESULTS_DIR / "STAGE34_FINAL_METRICS.json"))
    champ = final_metrics["stage34_champion"]
    assert champ["target_met"] is False
    assert champ["remaining_gap"] > 0.19
    assert final_metrics["governance_verdict"] == "YELLOW_SEARCH_ACTIVE_BELOW_TARGET"

def test_stage34_governance_verdict():
    audit = json.load(open(RESULTS_DIR / "STAGE34_LEAKAGE_AUDIT.json"))
    assert audit['verdict'] == "CLEAN_ZERO_LEAKAGE_CONFIRMED"
