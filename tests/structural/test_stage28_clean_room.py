"""
test_stage28_clean_room.py
PyTest Suite for Stage 28 Clean-Room Breakthrough Program & Governance Invariants
"""

import sys
import json
import hashlib
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage28"

EXPECTED_BENCHMARK_HASHES = {
    "stage10": "51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f",
    "D2": "758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8",
    "D3": "8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28",
    "D4": "4d06314ea713e102e7e8ae43da30c7c0fc2528f366043f75eab17fffe3a59e2c",
    "D5": "9571f096c14e4edc4d4a387062535385d9a0508570a7b0dd25002988037ffeea"
}

def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def test_stage28_frozen_benchmarks_immutability():
    for name, expected_hash in EXPECTED_BENCHMARK_HASHES.items():
        if name == "stage10":
            p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_manifest_stage10.csv"
        else:
            p = PROJECT_ROOT / "data" / "structural" / f"frozen_benchmark_{name}_manifest.csv"
        assert compute_sha256(p) == expected_hash

def test_stage28_d5_status_do_not_manufacture():
    meta = json.load(open(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_meta.json"))
    assert meta.get('status') == "DO_NOT_MANUFACTURE"

def test_stage28_blind_holdout_integrity():
    manifest_p = RESULTS_DIR / "STAGE28_BLIND_HOLDOUT_MANIFEST.json"
    assert manifest_p.exists()
    manifest = json.load(open(manifest_p))
    holdout_p = RESULTS_DIR / "STAGE28_BLIND_HOLDOUT_SET.csv"
    assert holdout_p.exists()
    assert compute_sha256(holdout_p) == manifest['sha256_hash']

def test_stage28_test_firewall_log_integrity():
    log_p = RESULTS_DIR / "STAGE28_TEST_FIREWALL_LOG.csv"
    assert log_p.exists()
    df_log = pd.read_csv(log_p)
    assert len(df_log) >= 2
    actions = df_log['action'].tolist()
    assert "FREEZE_BLIND_HOLDOUT_MANIFEST" in actions
    assert "EVALUATE_FROZEN_BLIND_HOLDOUT" in actions

def test_stage28_clean_feature_manifest_zero_post_mutation_leakage():
    manifest_p = RESULTS_DIR / "STAGE28_FEATURE_MANIFEST.json"
    assert manifest_p.exists()
    manifest = json.load(open(manifest_p))
    forbidden = [
        'delta_contacts', 'contacts_lost', 'contacts_gained',
        'delta_hbonds', 'ca_displacement', 'internal_deformation'
    ]
    for feat in forbidden:
        assert feat not in manifest['feature_list']

def test_stage28_duplicate_collapsing_and_auditing():
    dup_p = RESULTS_DIR / "STAGE28_DUPLICATE_AUDIT.csv"
    assert dup_p.exists()
    df_dup = pd.read_csv(dup_p)
    unique_bio = int(df_dup[df_dup['tier'] == 'Unique_Biological_Mutations']['count'].iloc[0])
    assert unique_bio == 112

def test_stage28_oracle_gap_distinguishes_clean_vs_leaked():
    oracle_p = RESULTS_DIR / "STAGE28_ORACLE_GAP_ANALYSIS.csv"
    assert oracle_p.exists()
    df_oracle = pd.read_csv(oracle_p)
    clean_r2 = float(df_oracle[df_oracle['condition'] == 'Clean_Baseline_Deployable']['R2'].iloc[0])
    leaked_r2 = float(df_oracle[df_oracle['condition'] == 'Oracle_B_Twin_Chain_Leakage']['R2'].iloc[0])
    assert clean_r2 < 0.0
    assert leaked_r2 > 0.50

def test_stage28_independent_reimplementation_identity():
    reimp_p = RESULTS_DIR / "STAGE28_INDEPENDENT_REIMPLEMENTATION.csv"
    assert reimp_p.exists()
    df_reimp = pd.read_csv(reimp_p)
    assert len(df_reimp) >= 2
    for _, r in df_reimp.iterrows():
        assert r['verification_status'] == "VERIFIED_EXACT"

def test_stage28_final_verdict_clean_but_below_target():
    board_p = RESULTS_DIR / "STAGE28_FINAL_SCOREBOARD.json"
    assert board_p.exists()
    board = json.load(open(board_p))
    assert board['metadata']['final_verdict'] == "YELLOW — CLEAN BUT BELOW TARGET"
    assert board['scoreboard']['Margin_Over_Stage_76'] < 0.0

def test_stage28_final_leaderboard_complete():
    lead_p = RESULTS_DIR / "STAGE28_FINAL_DDG_LEADERBOARD.csv"
    assert lead_p.exists()
    df_lead = pd.read_csv(lead_p)
    assert len(df_lead) == 6
    models = df_lead['Model'].tolist()
    assert any("Stage 76" in m for m in models)
    assert any("Stage 25" in m for m in models)
    assert any("Stage 28 Best" in m for m in models)
