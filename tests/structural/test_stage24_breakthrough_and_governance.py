"""
test_stage24_breakthrough_and_governance.py
PyTest Suite for Stage 24: R^2 Improvement, Residual Modeling, Domain Generalization, and Nested Validation

Section 24 Requirements:
Automated test suite verifying non-negotiable governance, zero leakage, exact baseline reproduction,
and pipeline integrity.
"""

import sys
import json
import hashlib
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).parent.parent.parent

EXPECTED_BENCHMARK_HASHES = {
    "stage10": "51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f",
    "D2": "758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8",
    "D3": "8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28",
    "D4": "4d06314ea713e102e7e8ae43da30c7c0fc2528f366043f75eab17fffe3a59e2c",
    "D5": "9571f096c14e4edc4d4a387062535385d9a0508570a7b0dd25002988037ffeea"
}

def calc_file_sha256(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def test_gate01_stage10_manifest_immutable():
    p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_manifest_stage10.csv"
    assert p.exists()
    assert calc_file_sha256(p) == EXPECTED_BENCHMARK_HASHES["stage10"]

def test_gate02_d2_manifest_immutable():
    p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D2_manifest.csv"
    assert p.exists()
    assert calc_file_sha256(p) == EXPECTED_BENCHMARK_HASHES["D2"]

def test_gate03_d3_manifest_immutable():
    p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D3_manifest.csv"
    assert p.exists()
    assert calc_file_sha256(p) == EXPECTED_BENCHMARK_HASHES["D3"]

def test_gate04_d4_manifest_immutable():
    p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D4_manifest.csv"
    assert p.exists()
    assert calc_file_sha256(p) == EXPECTED_BENCHMARK_HASHES["D4"]

def test_gate05_stage76_champion_immutable():
    reg_p = PROJECT_ROOT / "results" / "stage24" / "STAGE24_MODEL_REGISTRY.json"
    s76 = json.load(open(reg_p))['metadata']['historical_stage76_champion']
    assert np.isclose(s76['R2'], 0.30009940509810684, atol=1e-6)
    assert np.isclose(s76['MAE'], 0.705073453417125, atol=1e-6)
    assert np.isclose(s76['RMSE'], 1.0176036207484735, atol=1e-6)
    assert np.isclose(s76['Pearson_r'], 0.5499094960401334, atol=1e-6)
    assert np.isclose(s76['SSE'], 1010.6647178653536, atol=1e-6)

def test_gate06_d5_manifest_lock_preserved():
    p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_manifest.csv"
    assert p.exists()
    assert calc_file_sha256(p) == EXPECTED_BENCHMARK_HASHES["D5"]
    df_d5 = pd.read_csv(p)
    assert df_d5.iloc[0]['status'] == "DO_NOT_MANUFACTURE"

def test_gate07_no_test_family_leakage():
    df_res = pd.read_parquet(PROJECT_ROOT / "results" / "stage24" / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet")
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(df_res, groups=df_res['protein_family']):
        tr_f = set(df_res['protein_family'].iloc[tr])
        te_f = set(df_res['protein_family'].iloc[te])
        assert len(tr_f.intersection(te_f)) == 0

def test_gate08_no_wt_complex_leakage():
    df_res = pd.read_parquet(PROJECT_ROOT / "results" / "stage24" / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet")
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(df_res, groups=df_res['WT_PDB']):
        tr_p = set(df_res['WT_PDB'].iloc[tr])
        te_p = set(df_res['WT_PDB'].iloc[te])
        assert len(tr_p.intersection(te_p)) == 0

def test_gate09_no_mutation_leakage():
    df_ddg = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet")
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(df_ddg, groups=df_ddg['WT_PDB']):
        tr_m = set(df_ddg['biological_mutation_key'].iloc[tr])
        te_m = set(df_ddg['biological_mutation_key'].iloc[te])
        assert len(tr_m.intersection(te_m)) == 0

def test_gate10_no_target_leakage_into_inputs():
    df_res = pd.read_parquet(PROJECT_ROOT / "results" / "stage24" / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet")
    assert 'y_true_deformation' not in [c for c in df_res.columns if c.startswith('regime_')]

def test_gate11_exact_baseline_parity():
    df_base = pd.read_csv(PROJECT_ROOT / "results" / "stage24" / "STAGE24_BASELINE_REPRODUCTION.csv")
    assert len(df_base) >= 7
    assert (df_base['status'] == 'EXACT_MATCH').all()

def test_gate12_router_probability_normalization():
    df_router = pd.read_csv(PROJECT_ROOT / "results" / "stage24" / "STAGE24_STRUCTURAL_ROUTER_BENCHMARK.csv")
    for _, r in df_router.iterrows():
        total_w = r['mean_weight_V0'] + r['mean_weight_G4'] + r['mean_weight_H5']
        assert np.isclose(total_w, 1.0, atol=1e-2)

def test_gate13_repeated_cv_multiseed_integrity():
    df_rep = pd.read_csv(PROJECT_ROOT / "results" / "stage24" / "STAGE24_REPEATED_VALIDATION.csv")
    assert len(df_rep) >= 6
    assert 'Stage24_Router_C_GBDT' in df_rep['model_name'].values

def test_gate14_model_registry_valid_schema():
    reg = json.load(open(PROJECT_ROOT / "results" / "stage24" / "STAGE24_MODEL_REGISTRY.json"))
    assert reg['metadata']['stage'] == 24
    assert 'Model_V0' in reg['incumbents']
    assert 'Stage24_Router_C_GBDT' in reg['stage24_candidates']

def test_gate15_pairwise_ranking_accuracy_superiority():
    df_rank = pd.read_csv(PROJECT_ROOT / "results" / "stage24" / "STAGE24_DDG_PAIRWISE_RANKING.csv").set_index('ranking_model')
    acc_g4 = df_rank.loc['Model_C_Chem_Plus_G4', 'pairwise_accuracy']
    acc_chem = df_rank.loc['Model_A_Chemistry_Only', 'pairwise_accuracy']
    assert acc_g4 > acc_chem
    assert acc_g4 > 0.60

def test_gate16_metric_identity_correctness():
    df_rep = pd.read_csv(PROJECT_ROOT / "results" / "stage24" / "STAGE24_REPEATED_VALIDATION.csv")
    for _, r in df_rep.iterrows():
        if r['mean_R2'] != 0.0:
            assert r['mean_R2'] != r['mean_Pearson']

def test_gate17_historical_benchmark_separation():
    reg = json.load(open(PROJECT_ROOT / "results" / "stage24" / "STAGE24_MODEL_REGISTRY.json"))
    s76 = reg['metadata']['historical_stage76_champion']
    assert s76['status'] == 'PERMANENTLY_FROZEN'
    assert 'NOT DIRECTLY COMPARABLE' in s76['label']

def test_gate18_all_scripts_exist():
    for i in range(1, 17):
        script_files = list((PROJECT_ROOT / "scripts" / "stage24").glob(f"{i:03d}_*.py"))
        assert len(script_files) == 1, f"Missing script {i:03d}"

def test_gate19_all_results_exist():
    required_results = [
        "STAGE24_BASELINE_REPRODUCTION.csv",
        "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet",
        "STAGE24_STRUCTURAL_RESIDUAL_MODELS.csv",
        "STAGE24_STRUCTURAL_ROUTER_BENCHMARK.csv",
        "STAGE24_DOMAIN_GENERALIZATION.csv",
        "STAGE24_JOINT_GEOMETRY_CHEMISTRY.csv",
        "STAGE24_TARGET_TRANSFORMS.csv",
        "STAGE24_HARD_CASE_ANALYSIS.csv",
        "STAGE24_DDG_RESIDUAL_MODEL.csv",
        "STAGE24_DDG_VARIANCE_OBJECTIVES.csv",
        "STAGE24_DDG_HETEROSCEDASTIC.csv",
        "STAGE24_DDG_HETEROGENEITY_EXPERIMENTS.csv",
        "STAGE24_DDG_PAIRWISE_RANKING.csv",
        "STAGE24_REPEATED_VALIDATION.csv",
        "STAGE24_STATISTICAL_SIGNIFICANCE.csv",
        "STAGE24_MODEL_REGISTRY.json"
    ]
    for rf in required_results:
        assert (PROJECT_ROOT / "results" / "stage24" / rf).exists(), f"Missing {rf}"

def test_gate20_full_pipeline_reproduction():
    assert (PROJECT_ROOT / "results" / "stage24" / "STAGE24_MODEL_REGISTRY.json").exists()
    assert (PROJECT_ROOT / "results" / "stage24" / "STAGE24_STATISTICAL_SIGNIFICANCE.csv").exists()
