"""
test_stage32_esmgraph.py
Automated pytest test suite verifying Stage 32 governance, clean-room standards,
and evaluation artifacts.
"""

import json
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage32"

def test_stage32_artifacts_exist():
    required_files = [
        "STAGE32_FEATURE_PROVENANCE.csv",
        "STAGE32_EXTERNAL_OVERLAP_AUDIT.csv",
        "STAGE32_ABLATIONS.csv",
        "STAGE32_EXPERIMENT_HISTORY.csv",
        "STAGE32_FINAL_METRICS.json",
        "STAGE32_OOF_PREDICTIONS.parquet",
        "STAGE32_LEAKAGE_AUDIT.json",
        "STAGE32_INDEPENDENT_VERIFICATION.csv"
    ]
    for fname in required_files:
        assert (RESULTS_DIR / fname).exists(), f"Missing required artifact: {fname}"

def test_stage32_zero_complex_leakage():
    audit_df = pd.read_csv(RESULTS_DIR / "STAGE32_EXTERNAL_OVERLAP_AUDIT.csv")
    row = audit_df[audit_df['audit_category'] == "Complex / PDB Overlap"].iloc[0]
    assert row['overlapping_count'] == 0
    assert not row['leakage_detected']

def test_stage32_zero_mutation_leakage():
    audit_df = pd.read_csv(RESULTS_DIR / "STAGE32_EXTERNAL_OVERLAP_AUDIT.csv")
    row = audit_df[audit_df['audit_category'] == "Biological Mutation Identifier Overlap"].iloc[0]
    assert row['overlapping_count'] == 0
    assert not row['leakage_detected']

def test_stage32_benchmark_recomputation_exact():
    ver_df = pd.read_csv(RESULTS_DIR / "STAGE32_INDEPENDENT_VERIFICATION.csv")
    s76 = ver_df[ver_df['model_name'] == "Stage_76_Baseline_Anchor"].iloc[0]
    assert pytest.approx(s76['R2'], 1e-5) == 0.300099
    assert pytest.approx(s76['SSE'], 1e-3) == 1010.665

def test_stage32_deep_boost_improvement():
    ver_df = pd.read_csv(RESULTS_DIR / "STAGE32_INDEPENDENT_VERIFICATION.csv")
    s76 = ver_df[ver_df['model_name'] == "Stage_76_Baseline_Anchor"].iloc[0]
    s32 = ver_df[ver_df['model_name'] == "Stage_32_Multimodal_Deep_Boost"].iloc[0]
    assert s32['SSE'] < s76['SSE']
    assert s32['R2'] > s76['R2']

def test_stage32_governance_verdict():
    audit = json.load(open(RESULTS_DIR / "STAGE32_LEAKAGE_AUDIT.json"))
    assert audit['verdict'] == "CLEAN_ZERO_LEAKAGE_CONFIRMED"
