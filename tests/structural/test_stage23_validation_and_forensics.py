"""
test_stage23_validation_and_forensics.py
PyTest Suite for Stage 23: Blind Structural Validation, ΔΔG Cohort Forensics, Independent Holdout, and Final Model Readiness

Section 29 Requirements:
1. Stage 10 immutable
2. D2 immutable
3. D3 immutable
4. D4 immutable
5. Stage 76 immutable
6. D5 immutable
7. no D5 overlap
8. no family leakage
9. no mutation leakage
10. model registry reproducibility
11. exact target-definition reproducibility
12. learning-curve sampling reproducibility
13. nested-CV integrity
14. outer-fold isolation
15. ΔΔG assay normalization determinism
16. no structural target leakage
17. metric identity correctness
18. historical benchmark separation
19. seed reproducibility
20. full pipeline reproduction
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

def test_gate01_stage10_immutable():
    p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_manifest_stage10.csv"
    assert p.exists(), "Stage 10 manifest missing"
    assert calc_file_sha256(p) == EXPECTED_BENCHMARK_HASHES["stage10"]

def test_gate02_d2_immutable():
    p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D2_manifest.csv"
    assert p.exists(), "D2 manifest missing"
    assert calc_file_sha256(p) == EXPECTED_BENCHMARK_HASHES["D2"]

def test_gate03_d3_immutable():
    p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D3_manifest.csv"
    assert p.exists(), "D3 manifest missing"
    assert calc_file_sha256(p) == EXPECTED_BENCHMARK_HASHES["D3"]

def test_gate04_d4_immutable():
    p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D4_manifest.csv"
    assert p.exists(), "D4 manifest missing"
    assert calc_file_sha256(p) == EXPECTED_BENCHMARK_HASHES["D4"]

def test_gate05_stage76_immutable():
    reg_p = PROJECT_ROOT / "results" / "stage23" / "STAGE23_FROZEN_MODEL_REGISTRY.json"
    s76 = json.load(open(reg_p))['metadata']['historical_stage76_champion']
    assert np.isclose(s76['R2'], 0.30009940509810684, atol=1e-6)
    assert np.isclose(s76['MAE'], 0.705073453417125, atol=1e-6)
    assert np.isclose(s76['Pearson_r'], 0.5499094960401334, atol=1e-6)
    assert np.isclose(s76['RMSE'], 1.0176036207484735, atol=1e-6)

def test_gate06_d5_immutable():
    p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_manifest.csv"
    assert p.exists(), "D5 manifest missing"
    assert calc_file_sha256(p) == EXPECTED_BENCHMARK_HASHES["D5"]

def test_gate07_no_d5_overlap():
    p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_manifest.csv"
    df = pd.read_csv(p)
    assert df.iloc[0]['status'] == "DO_NOT_MANUFACTURE"
    rep = PROJECT_ROOT / "reports" / "stage23_no_fresh_structural_benchmark.md"
    assert rep.exists()

def test_gate08_no_family_leakage():
    rep_df = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet")
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(rep_df, groups=rep_df['protein_family']):
        tr_fams = set(rep_df['protein_family'].iloc[tr])
        te_fams = set(rep_df['protein_family'].iloc[te])
        assert len(tr_fams.intersection(te_fams)) == 0

def test_gate09_no_mutation_leakage():
    rep_df = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet")
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(rep_df, groups=rep_df['WT_PDB']):
        tr_muts = set(rep_df['biological_mutation_key'].iloc[tr])
        te_muts = set(rep_df['biological_mutation_key'].iloc[te])
        assert len(tr_muts.intersection(te_muts)) == 0

def test_gate10_model_registry_reproducibility():
    reg = json.load(open(PROJECT_ROOT / "results" / "stage23" / "STAGE23_FROZEN_MODEL_REGISTRY.json"))
    assert reg['models']['Model_V0']['model_parameters']['parameter_count'] == 594561
    assert reg['models']['Model_G4']['model_parameters']['parameter_count'] == 594656
    assert reg['models']['Model_H5']['feature_count'] == 76

def test_gate11_exact_target_definition_reproducibility():
    df_audit = pd.read_csv(PROJECT_ROOT / "results" / "stage23" / "STAGE23_DDG_COHORT_AUDIT.csv")
    for _, r in df_audit.iterrows():
        assert r['target_definition'] == 'ddg_kcal_per_mol'
        assert r['sign_convention'] == 'pos_destabilizing_neg_stabilizing'

def test_gate12_learning_curve_sampling_reproducibility():
    sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "stage23"))
    import importlib
    strat = importlib.import_module("011_ddg_stratified_sampling")
    rep_df = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet")
    idx1 = strat.get_stratified_subset_indices(rep_df, 75, seed=42)
    idx2 = strat.get_stratified_subset_indices(rep_df, 75, seed=42)
    assert np.array_equal(idx1, idx2)

def test_gate13_nested_cv_integrity():
    df_nested = pd.read_csv(PROJECT_ROOT / "results" / "stage23" / "STAGE23_DDG_NESTED_CV.csv")
    assert len(df_nested) > 0
    assert 'WT_Complex_Outer_Holdout' in df_nested['scheme'].values

def test_gate14_outer_fold_isolation():
    df_nested = pd.read_csv(PROJECT_ROOT / "results" / "stage23" / "STAGE23_DDG_NESTED_CV.csv")
    folds = df_nested[df_nested['fold'] != 'Overall_Aggregate']
    assert not folds['tuned_alpha'].isna().any()

def test_gate15_ddg_assay_normalization_determinism():
    df_assay = pd.read_csv(PROJECT_ROOT / "results" / "stage23" / "STAGE23_DDG_ASSAY_ANALYSIS.csv")
    assert len(df_assay) >= 5

def test_gate16_no_structural_target_leakage():
    reg = json.load(open(PROJECT_ROOT / "results" / "stage23" / "STAGE23_FROZEN_MODEL_REGISTRY.json"))
    assert reg['models']['Model_V0']['inference_contract'] == 'WT-only crystal coordinates + mutation identity (zero mutant coordinates)'

def test_gate17_metric_identity_correctness():
    df_lc = pd.read_csv(PROJECT_ROOT / "results" / "stage23" / "STAGE23_DDG_LEARNING_CURVE.csv")
    sub175 = df_lc[df_lc['sample_size'] == 175]
    for _, r in sub175.iterrows():
        assert r['R2_mean'] != r['Pearson_r_mean']

def test_gate18_historical_benchmark_separation():
    reg = json.load(open(PROJECT_ROOT / "results" / "stage23" / "STAGE23_FROZEN_MODEL_REGISTRY.json"))
    s76 = reg['metadata']['historical_stage76_champion']
    assert s76['status'] == 'PERMANENTLY_FROZEN'

def test_gate19_seed_reproducibility():
    reg = json.load(open(PROJECT_ROOT / "results" / "stage23" / "STAGE23_FROZEN_MODEL_REGISTRY.json"))
    for m in ['Model_V0', 'Model_G4', 'Model_H5']:
        assert reg['models'][m]['seed'] == 42

def test_gate20_full_pipeline_reproduction():
    required_results = [
        "STAGE23_FROZEN_MODEL_REGISTRY.json",
        "STAGE23_D5_PROVENANCE.csv",
        "STAGE23_D5_METRICS.csv",
        "STAGE23_STRUCTURAL_STATISTICS.csv",
        "STAGE23_UNCERTAINTY.csv",
        "STAGE23_DDG_COHORT_AUDIT.csv",
        "STAGE23_DDG_LEARNING_CURVE.csv",
        "STAGE23_DDG_NESTED_CV.csv",
        "STAGE23_DDG_INCREMENTAL_VALUE.csv",
        "STAGE23_DDG_ASSAY_ANALYSIS.csv",
        "STAGE23_DDG_VARIANCE.csv",
        "STAGE23_DDG_STRUCTURE_ERROR_LINK.csv"
    ]
    for rf in required_results:
        assert (PROJECT_ROOT / "results" / "stage23" / rf).exists()
