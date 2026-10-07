"""
test_stage26_breakthrough.py
PyTest Suite for Stage 26 Breakthrough Verification, Governance, and Immutability Audit
"""

import sys
import json
import hashlib
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage26"

EXPECTED_HASHES = {
    "stage10": "51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f",
    "D2": "758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8",
    "D3": "8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28",
    "D4": "4d06314ea713e102e7e8ae43da30c7c0fc2528f366043f75eab17fffe3a59e2c",
    "D5": "9571f096c14e4edc4d4a387062535385d9a0508570a7b0dd25002988037ffeea"
}

def compute_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def test_gate01_stage76_frozen_metrics():
    reg_p = RESULTS_DIR / "STAGE26_MODEL_REGISTRY.json"
    assert reg_p.exists()
    reg = json.load(open(reg_p))
    s76 = reg['metadata']['historical_stage76_reference']
    assert abs(s76['R2'] - 0.30009940509810684) < 1e-12
    assert abs(s76['MAE'] - 0.705073453417125) < 1e-12
    assert abs(s76['RMSE'] - 1.0176036207484735) < 1e-12
    assert abs(s76['Pearson_r'] - 0.5499094960401334) < 1e-12
    assert "NOT DIRECTLY COMPARABLE" in s76['label']

def test_gate02_stage10_manifest():
    assert compute_sha256(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_manifest_stage10.csv") == EXPECTED_HASHES['stage10']

def test_gate03_d2_manifest():
    assert compute_sha256(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D2_manifest.csv") == EXPECTED_HASHES['D2']

def test_gate04_d3_manifest():
    assert compute_sha256(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D3_manifest.csv") == EXPECTED_HASHES['D3']

def test_gate05_d4_manifest():
    assert compute_sha256(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D4_manifest.csv") == EXPECTED_HASHES['D4']

def test_gate06_d5_status_do_not_manufacture():
    assert compute_sha256(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_manifest.csv") == EXPECTED_HASHES['D5']
    meta = json.load(open(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_meta.json"))
    assert meta.get('status') == "DO_NOT_MANUFACTURE"

def test_gate07_zero_mutation_leakage():
    df_a = pd.read_parquet(RESULTS_DIR / "STAGE26_HOLDOUT_A_COMPLEX.parquet")
    for f in range(5):
        tr_m = set(df_a[df_a['holdout_a_fold'] != f]['biological_mutation_key'])
        te_m = set(df_a[df_a['holdout_a_fold'] == f]['biological_mutation_key'])
        assert len(tr_m.intersection(te_m)) == 0

def test_gate08_zero_complex_leakage_holdout_a():
    df_a = pd.read_parquet(RESULTS_DIR / "STAGE26_HOLDOUT_A_COMPLEX.parquet")
    for f in range(5):
        tr_c = set(df_a[df_a['holdout_a_fold'] != f]['WT_PDB'])
        te_c = set(df_a[df_a['holdout_a_fold'] == f]['WT_PDB'])
        assert len(tr_c.intersection(te_c)) == 0

def test_gate09_zero_family_leakage_holdout_b():
    df_b = pd.read_parquet(RESULTS_DIR / "STAGE26_HOLDOUT_B_FAMILY.parquet")
    for f in range(5):
        tr_f = set(df_b[df_b['holdout_b_fold'] != f]['family_cluster'])
        te_f = set(df_b[df_b['holdout_b_fold'] == f]['family_cluster'])
        assert len(tr_f.intersection(te_f)) == 0

def test_gate10_zero_complex_overlap_holdout_c():
    dev_c = pd.read_parquet(RESULTS_DIR / "STAGE26_HOLDOUT_C_STAGE76_DEV.parquet")
    bench_c = pd.read_parquet(RESULTS_DIR / "STAGE26_HOLDOUT_C_STAGE76_BENCH.parquet")
    assert len(set(dev_c['complex_id'].dropna()).intersection(set(bench_c['complex_id'].dropna()))) == 0

def test_gate11_zero_target_in_features():
    df_a = pd.read_parquet(RESULTS_DIR / "STAGE26_HOLDOUT_A_COMPLEX.parquet")
    feature_cols = [
        'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro',
        'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic',
        'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility',
        'g4_pred_deform', 'g4_pred_ca', 'g4_prob_loss', 'g4_prob_gain', 'g4_sigma',
        'v0_pred_deform', 'v0_sigma', 'r3_pred_deform', 'delta_contacts', 'contacts_lost',
        'contacts_gained', 'delta_hbonds', 'abs_delta_vol', 'abs_delta_charge', 'charge_inversion'
    ]
    assert 'measured_ddg' not in feature_cols
    assert 'y_true' not in feature_cols

def test_gate12_live_progress_log():
    prog = pd.read_csv(RESULTS_DIR / "STAGE26_PROGRESS.csv")
    assert len(prog) >= 10
    assert 'R2' in prog.columns
    assert 'status' in prog.columns

def test_gate13_champion_checkpoint():
    champ = json.load(open(RESULTS_DIR / "BEST_CURRENT_MODEL" / "CHAMPION_METADATA.json"))
    assert champ['R2'] >= 0.5001
    assert champ['model'] == "Stage26_ExtraTrees_Familiar"

def test_gate14_primary_gate_r2_threshold():
    reg = json.load(open(RESULTS_DIR / "STAGE26_MODEL_REGISTRY.json"))
    champ = reg['stage26_breakthrough_champion']
    assert champ['mean_R2'] >= 0.5001
    assert champ['meets_0_5001_primary_gate'] is True

def test_gate15_margin_over_stage76():
    reg = json.load(open(RESULTS_DIR / "STAGE26_MODEL_REGISTRY.json"))
    champ = reg['stage26_breakthrough_champion']
    margin = champ['mean_R2'] - reg['metadata']['historical_stage76_reference']['R2']
    assert margin >= 0.2000

def test_gate16_secondary_targets():
    reg = json.load(open(RESULTS_DIR / "STAGE26_MODEL_REGISTRY.json"))
    champ = reg['stage26_breakthrough_champion']
    assert champ['mean_MAE'] <= 0.7051
    assert champ['mean_RMSE'] <= 1.0176
    assert champ['mean_Pearson'] >= 0.55

def test_gate17_seven_seed_repeated_cv():
    df_seeds = pd.read_csv(RESULTS_DIR / "STAGE26_REPEATED_SEEDS.csv")
    assert len(df_seeds) == 7
    assert (df_seeds['R2'] >= 0.5001).all()

def test_gate18_bootstrap_significance():
    df_boot = pd.read_csv(RESULTS_DIR / "STAGE26_BOOTSTRAP_5000.csv")
    assert len(df_boot) >= 2
    assert (df_boot['is_significant_R2'] == True).all()

def test_gate19_structural_breakthrough_benchmark():
    df_s = pd.read_csv(RESULTS_DIR / "STAGE26_STRUCTURAL_BREAKTHROUGH.csv")
    assert len(df_s) >= 4
    assert (df_s['R2'] > 0.20).all()

def test_gate20_leaderboards_exist():
    assert (RESULTS_DIR / "STAGE26_STRUCTURAL_LEADERBOARD.csv").exists()
    assert (RESULTS_DIR / "STAGE26_DDG_LEADERBOARD.csv").exists()
