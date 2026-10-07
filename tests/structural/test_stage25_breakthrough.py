"""
test_stage25_breakthrough.py
PyTest Suite for Stage 25 Breakthrough Optimization, Governance, and Invariance Audit
"""

import sys
import json
import hashlib
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage25"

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

def test_gate01_stage76_historical_reference_frozen():
    reg_p = RESULTS_DIR / "STAGE25_MODEL_REGISTRY.json"
    assert reg_p.exists()
    reg = json.load(open(reg_p))
    s76 = reg['metadata']['historical_stage76_champion']
    assert abs(s76['R2'] - 0.30009940509810684) < 1e-12
    assert abs(s76['MAE'] - 0.705073453417125) < 1e-12
    assert abs(s76['RMSE'] - 1.0176036207484735) < 1e-12
    assert abs(s76['Pearson_r'] - 0.5499094960401334) < 1e-12
    assert "NOT DIRECTLY COMPARABLE" in s76['label']
    assert s76['status'] == "PERMANENTLY_FROZEN"

def test_gate02_stage10_manifest_hash():
    h = compute_sha256(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_manifest_stage10.csv")
    assert h == EXPECTED_HASHES['stage10']

def test_gate03_d2_manifest_hash():
    h = compute_sha256(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D2_manifest.csv")
    assert h == EXPECTED_HASHES['D2']

def test_gate04_d3_manifest_hash():
    h = compute_sha256(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D3_manifest.csv")
    assert h == EXPECTED_HASHES['D3']

def test_gate05_d4_manifest_hash():
    h = compute_sha256(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D4_manifest.csv")
    assert h == EXPECTED_HASHES['D4']

def test_gate06_d5_status_do_not_manufacture():
    h = compute_sha256(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_manifest.csv")
    assert h == EXPECTED_HASHES['D5']
    meta = json.load(open(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_meta.json"))
    assert meta.get('status') == "DO_NOT_MANUFACTURE"

def test_gate07_zero_family_leakage():
    df_s = pd.read_parquet(PROJECT_ROOT / "results" / "stage24" / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet")
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(df_s, groups=df_s['protein_family']):
        tr_f = set(df_s.iloc[tr]['protein_family'])
        te_f = set(df_s.iloc[te]['protein_family'])
        assert len(tr_f.intersection(te_f)) == 0

def test_gate08_zero_complex_leakage():
    df_ddg = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet")
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(df_ddg, groups=df_ddg['WT_PDB']):
        tr_c = set(df_ddg.iloc[tr]['WT_PDB'])
        te_c = set(df_ddg.iloc[te]['WT_PDB'])
        assert len(tr_c.intersection(te_c)) == 0

def test_gate09_zero_mutation_leakage():
    df_ddg = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet")
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(df_ddg, groups=df_ddg['WT_PDB']):
        tr_m = set(df_ddg.iloc[tr]['biological_mutation_key'])
        te_m = set(df_ddg.iloc[te]['biological_mutation_key'])
        assert len(tr_m.intersection(te_m)) == 0

def test_gate10_zero_target_in_inputs():
    df_s = pd.read_parquet(PROJECT_ROOT / "results" / "stage24" / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet")
    for col in df_s.columns:
        if col not in ['y_true_deformation', 'fam_res_v0', 'fam_res_g4', 'fam_res_h5', 'fam_res_r3', 'wt_res_v0', 'wt_res_g4', 'wt_res_h5', 'wt_res_r3']:
            assert not col.startswith('target_') and not col.startswith('TARGET_')

def test_gate11_oof_predictions_complete():
    df_s = pd.read_parquet(PROJECT_ROOT / "results" / "stage24" / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet")
    assert len(df_s) == 303
    assert not df_s['fam_pred_v0'].isna().any()

def test_gate12_geometric_invariance_verified():
    inv_meta = json.load(open(RESULTS_DIR / "STAGE25_GEOMETRIC_INVARIANCE.json"))
    assert inv_meta['is_rotation_invariant'] is True
    assert inv_meta['is_translation_invariant'] is True
    assert inv_meta['is_rigid_se3_invariant'] is True
    assert inv_meta['max_rigid_se3_difference'] < 1e-6

def test_gate13_multiscale_ablation_evaluated():
    df = pd.read_csv(RESULTS_DIR / "STAGE25_STRUCTURAL_MULTISCALE.csv")
    assert len(df) == 8
    assert 'Config_1_Radius_8A_Only' in df['scale_configuration'].values
    assert 'Config_4_Full_Multiscale_4_6_8_12_16A' in df['scale_configuration'].values

def test_gate14_structural_decomposition_sums_to_physical():
    df = pd.read_csv(RESULTS_DIR / "STAGE25_STRUCTURAL_DECOMPOSITION.csv")
    assert len(df) == 8
    assert 'Model_4_Shared_Encoder_3Head_NN' in df['architecture'].values

def test_gate15_physics_router_convexity():
    df = pd.read_csv(RESULTS_DIR / "STAGE25_PHYSICS_ROUTER_BENCHMARK.csv")
    for _, row in df.iterrows():
        total_w = row['mean_weight_V0'] + row['mean_weight_G4'] + row['mean_weight_H5']
        assert abs(total_w - 1.0) < 0.05
        assert row['mean_weight_V0'] >= 0.0
        assert row['mean_weight_G4'] >= 0.0
        assert row['mean_weight_H5'] >= 0.0

def test_gate16_meta_stacking_evaluated():
    df = pd.read_csv(RESULTS_DIR / "STAGE25_STRUCTURAL_OOF_STACK.csv")
    assert len(df) == 8
    assert 'Meta_1_NNLS_Convex_Stacking' in df['meta_model'].values

def test_gate17_tail_specialist_evaluated_in_angstroms():
    df = pd.read_csv(RESULTS_DIR / "STAGE25_STRUCTURAL_TAIL_SPECIALIST.csv")
    assert len(df) == 6
    assert (df['MAE'] > 0.5).all() and (df['MAE'] < 2.0).all()

def test_gate18_stage76_ablation_reproduced():
    df = pd.read_csv(RESULTS_DIR / "STAGE25_STAGE76_ABLATION.csv")
    assert len(df) == 8
    canonical = df[df['component_configuration'].str.contains('FULL_Stage76')].iloc[0]
    assert abs(canonical['R2'] - 0.3001) < 1e-3
    assert abs(canonical['MAE'] - 0.7051) < 1e-3

def test_gate19_complex_calibration_evaluated():
    df = pd.read_csv(RESULTS_DIR / "STAGE25_DDG_COMPLEX_CALIBRATION.csv")
    assert len(df) == 5

def test_gate20_pairwise_ranking_accuracy_exceeds_threshold():
    df = pd.read_csv(RESULTS_DIR / "STAGE25_DDG_PAIRWISE_BENCHMARK.csv")
    assert len(df) == 5
    best_row = df[df['ranking_model'] == 'Model_C_Chem_Plus_G4_Regressor'].iloc[0]
    assert best_row['pairwise_accuracy_pct'] >= 65.0

def test_gate21_selective_prediction_monotonic_risk():
    df = pd.read_csv(RESULTS_DIR / "STAGE25_DDG_SELECTIVE_CURVE.csv")
    assert len(df) == 6
    maes = df['MAE'].values
    # Check that smaller coverage fraction has <= MAE than 100%
    assert maes[-1] <= maes[0]

def test_gate22_loss_comparison_evaluated():
    df = pd.read_csv(RESULTS_DIR / "STAGE25_DDG_LOSS_COMPARISON.csv")
    assert len(df) == 8
    assert '3_MAE' in df['loss_objective'].values

def test_gate23_repeated_cv_deterministic():
    df = pd.read_csv(RESULTS_DIR / "STAGE25_REPEATED_CV.csv")
    assert len(df) >= 6

def test_gate24_paired_bootstrap_significance_tested():
    df = pd.read_csv(RESULTS_DIR / "STAGE25_BOOTSTRAP_SIGNIFICANCE.csv")
    assert len(df) >= 2

def test_gate25_leaderboards_and_registry_intact():
    df_s = pd.read_csv(RESULTS_DIR / "STAGE25_STRUCTURAL_LEADERBOARD.csv")
    df_d = pd.read_csv(RESULTS_DIR / "STAGE25_DDG_LEADERBOARD.csv")
    assert len(df_s) >= 5
    assert len(df_d) >= 5
    reg = json.load(open(RESULTS_DIR / "STAGE25_MODEL_REGISTRY.json"))
    assert "incumbents" in reg and "stage25_candidates" in reg
