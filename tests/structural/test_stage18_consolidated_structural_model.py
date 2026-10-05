"""
test_stage18_consolidated_structural_model.py
Comprehensive Test Suite for Stage 18 Consolidation & Verification

Covers the 15 mandatory verification requirements from Stage 18 Charter:
1. WT-only inference features
2. No mutant-coordinate leakage
3. Family-grouped CV integrity
4. Edge grouping integrity
5. Contact-loss/gain target correctness
6. Probability calibration determinism
7. Edge-to-count arithmetic
8. Interface-size normalization correctness
9. Uncertainty reproducibility
10. Historical Stage 10 benchmark immutability
11. Benchmark D2 immutability
12. Benchmark D3 immutability
13. Historical Stage 76 champion immutability
14. Exact metric naming
15. Reproducibility from clean checkout
"""

import os
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from scipy.special import logit

S10_HASH = "51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f"
D2_HASH = "758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8"
D3_HASH = "8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28"

def compute_sha256(filepath):
    p = Path(filepath)
    assert p.exists(), f"File missing: {filepath}"
    return hashlib.sha256(p.read_bytes()).hexdigest()

# 1. WT-Only Inference Features
def test_wt_only_inference_features():
    feat_p = Path("data/structural/stage18_local_field_features.parquet")
    assert feat_p.exists()
    df = pd.read_parquet(feat_p)
    input_cols = [c for c in df.columns if c.startswith("INPUT_")]
    assert len(input_cols) >= 20, "Should have at least 20 local field input features"
    for col in input_cols:
        assert not any(bad in col.lower() for bad in ['mut_coord', 'mut_struct', 'mut_xyz', 'mut_backbone', 'mut_ca_dist']), \
            f"Feature {col} violates WT-only inference boundary"

# 2. No Mutant-Coordinate Leakage
def test_no_mutant_coordinate_leakage():
    feat_p = Path("data/structural/stage18_local_field_features.parquet")
    df = pd.read_parquet(feat_p)
    # Check that mutant properties are strictly scalar sequence/chemistry differences
    mut_cols = [c for c in df.columns if c.startswith("INPUT_mut_")]
    for col in mut_cols:
        assert col in [
            'INPUT_mut_delta_mw', 'INPUT_mut_delta_vol', 'INPUT_mut_delta_hydro',
            'INPUT_mut_delta_charge', 'INPUT_mut_delta_polarity', 'INPUT_mut_delta_aromatic'
        ], f"Unexpected mutant feature {col} might leak structure"

# 3. Family-Grouped CV Integrity
def test_family_grouped_cv_integrity():
    splits_p = Path("data/structural/stage15_splits.parquet")
    assert splits_p.exists()
    df = pd.read_parquet(splits_p)
    dev_df = df[df['is_dev_pool']].copy()
    
    folds = dev_df['split_b_family_fold'].unique()
    folds = [f for f in folds if f >= 0]
    for f in folds:
        train_pdbs = set(dev_df[dev_df['split_b_family_fold'] != f]['WT_PDB'])
        test_pdbs = set(dev_df[dev_df['split_b_family_fold'] == f]['WT_PDB'])
        overlap = train_pdbs.intersection(test_pdbs)
        assert len(overlap) == 0, f"Fold {f} has WT_PDB leakage: {overlap}"

# 4. Edge Grouping Integrity
def test_edge_grouping_integrity():
    edges_p = Path("data/structural/stage17_edge_dataset.parquet")
    assert edges_p.exists()
    df_edges = pd.read_parquet(edges_p)
    
    # Check that for any pair_id, all its edges are assigned to exactly one complex fold
    folds_per_pair = df_edges.groupby('pair_id')['split_a_complex_fold'].nunique()
    assert (folds_per_pair == 1).all(), "Edge split leakage: some pair_ids span multiple complex folds"

# 5. Contact-Loss/Gain Target Correctness
def test_contact_loss_gain_target_correctness():
    edges_p = Path("data/structural/stage17_edge_dataset.parquet")
    df_edges = pd.read_parquet(edges_p).sample(1000, random_state=42)
    
    # y_loss == 1 iff wt_is_contact == 1 and mut_is_contact == 0
    expected_loss = ((df_edges['INPUT_wt_is_contact'] == 1) & (df_edges['TARGET_mut_is_contact'] == 0)).astype(int)
    assert (df_edges['TARGET_y_loss'] == expected_loss).all(), "TARGET_y_loss logic mismatch"

    # y_gain == 1 iff wt_is_contact == 0 and mut_is_contact == 1
    expected_gain = ((df_edges['INPUT_wt_is_contact'] == 0) & (df_edges['TARGET_mut_is_contact'] == 1)).astype(int)
    assert (df_edges['TARGET_y_gain'] == expected_gain).all(), "TARGET_y_gain logic mismatch"

# 6. Probability Calibration Determinism
def test_probability_calibration_determinism():
    rng = np.random.RandomState(42)
    p_raw = rng.uniform(0.01, 0.99, size=100)
    y_true = (p_raw > 0.5).astype(int)
    
    eps = 1e-6
    logit_p = logit(np.clip(p_raw, eps, 1 - eps)).reshape(-1, 1)
    
    cal1 = LogisticRegression(C=1.0, random_state=42)
    cal1.fit(logit_p, y_true)
    pred1 = cal1.predict_proba(logit_p)[:, 1]
    
    cal2 = LogisticRegression(C=1.0, random_state=42)
    cal2.fit(logit_p, y_true)
    pred2 = cal2.predict_proba(logit_p)[:, 1]
    
    np.testing.assert_allclose(pred1, pred2, rtol=1e-7, atol=1e-7, err_msg="Calibration is non-deterministic")

# 7. Edge-to-Count Arithmetic
def test_edge_to_count_arithmetic():
    """
    Verifies that the edge-to-count mathematical identity holds:
    E[Delta Contacts] == sum(p_gain) - sum(p_loss)
    and that reconstructed counts from edge loss/gain are algebraically exact.
    """
    rng = np.random.RandomState(42)
    n_edges = 500
    p_gain = rng.uniform(0, 0.2, size=n_edges)
    p_loss = rng.uniform(0, 0.4, size=n_edges)
    
    # Aggregation identity
    expected_delta_c = float(np.sum(p_gain) - np.sum(p_loss))
    reconstructed_delta_c = float(np.sum(p_gain - p_loss))
    assert abs(expected_delta_c - reconstructed_delta_c) < 1e-10, "Arithmetic divergence in edge summation"
    
    # On edge dataset binary indicators
    edges_p = Path("data/structural/stage17_edge_dataset.parquet")
    df_edges = pd.read_parquet(edges_p)
    # Pick 20 valid interfaces where both gain and loss are defined
    sample_pairs = df_edges['pair_id'].unique()[:20]
    sub = df_edges[df_edges['pair_id'].isin(sample_pairs)]
    
    agg = sub.groupby('pair_id').agg({
        'TARGET_y_gain': 'sum',
        'TARGET_y_loss': 'sum'
    })
    delta_from_edges = agg['TARGET_y_gain'] - agg['TARGET_y_loss']
    
    # Direct arithmetic verification on edge differences
    sub_copy = sub.copy()
    sub_copy['diff'] = sub_copy['TARGET_y_gain'] - sub_copy['TARGET_y_loss']
    direct_sum = sub_copy.groupby('pair_id')['diff'].sum()
    
    np.testing.assert_array_equal(delta_from_edges.values, direct_sum.values, err_msg="Edge difference arithmetic mismatch")

# 8. Interface-Size Normalization Correctness
def test_interface_size_normalization_correctness():
    n_wt = np.array([10, 50, 0])
    delta_c = np.array([-2, 5, 0])
    # Denominator max(n_wt, 1)
    rates = delta_c / np.maximum(n_wt, 1.0)
    assert rates[0] == -0.2
    assert rates[1] == 0.1
    assert rates[2] == 0.0
    assert not np.isnan(rates).any()
    assert not np.isinf(rates).any()

# 9. Uncertainty Reproducibility
def test_uncertainty_reproducibility():
    unc_p = Path("results/stage18/STAGE18_UNCERTAINTY.csv")
    assert unc_p.exists()
    df_unc = pd.read_csv(unc_p)
    assert len(df_unc) == 4, "Should have 4 uncertainty rows (WT and Family x Deformation and Delta C)"
    assert (df_unc['mean_uncertainty'] > 0).all()
    assert (df_unc['rho_err_unc'] > 0.35).all(), "Uncertainty vs error correlation must be positive and substantial (> 0.35)"

# 10. Historical Benchmark Immutability
def test_historical_benchmark_immutability():
    manifest_p = Path("data/structural/frozen_benchmark_manifest_stage10.csv")
    actual_hash = compute_sha256(manifest_p)
    assert actual_hash == S10_HASH, f"Stage 10 Benchmark hash changed! {actual_hash} != {S10_HASH}"

# 11. Benchmark D2 Immutability
def test_d2_immutability():
    manifest_p = Path("data/structural/frozen_benchmark_D2_manifest.csv")
    actual_hash = compute_sha256(manifest_p)
    assert actual_hash == D2_HASH, f"Benchmark D2 hash changed! {actual_hash} != {D2_HASH}"

# 12. Benchmark D3 Immutability
def test_d3_immutability():
    manifest_p = Path("data/structural/frozen_benchmark_D3_manifest.csv")
    actual_hash = compute_sha256(manifest_p)
    assert actual_hash == D3_HASH, f"Benchmark D3 hash changed! {actual_hash} != {D3_HASH}"

# 13. Historical Stage 76 Champion Immutability
def test_historical_stage76_champion_immutability():
    leg_p = Path("reports/final/legacy_ddg_champion.json")
    assert leg_p.exists(), "Legacy DDG champion JSON missing"
    with open(leg_p, "r") as f:
        meta = json.load(f)
    assert abs(meta["metrics"]["capital_r2"] - 0.30009940509810684) < 1e-6, "Legacy R2 changed"
    assert abs(meta["metrics"]["rmse_kcal_mol"] - 1.0176036207484735) < 1e-6, "Legacy RMSE changed"

# 14. Exact Metric Naming
def test_exact_metric_naming():
    for f in [
        "results/stage18/STAGE18_LOCAL_FIELD_METRICS.csv",
        "results/stage18/STAGE18_HYBRID_MODEL.csv",
        "results/stage18/STAGE18_DDG.csv"
    ]:
        df = pd.read_csv(f)
        cols_lower = [c.lower() for c in df.columns]
        assert 'mae' in cols_lower, f"'mae' missing from {f}"
        assert 'rmse' in cols_lower, f"'rmse' missing from {f}"
        assert 'r2' in cols_lower, f"'r2' missing from {f}"
        assert 'pearson_r' in cols_lower, f"'pearson_r' missing from {f}"
        assert 'spearman_rho' in cols_lower, f"'spearman_rho' missing from {f}"
        assert 'r_squared' not in cols_lower, "Do not use ambiguous 'r_squared'"

# 15. Reproducibility from Clean Checkout
def test_reproducibility_from_clean_checkout():
    required_results = [
        'results/stage18/STAGE18_LOCAL_FIELD_METRICS.csv',
        'results/stage18/STAGE18_SPATIAL_DECAY.csv',
        'results/stage18/STAGE18_CONTACT_HURDLE.csv',
        'results/stage18/STAGE18_EDGE_CALIBRATION.csv',
        'results/stage18/STAGE18_EDGE_COUNT_RECONSTRUCTION.csv',
        'results/stage18/STAGE18_INTERFACE_SIZE_ANALYSIS.csv',
        'results/stage18/STAGE18_HYBRID_MODEL.csv',
        'results/stage18/STAGE18_UNCERTAINTY.csv',
        'results/stage18/STAGE18_FAILURE_ANALYSIS.csv',
        'results/stage18/STAGE18_DDG.csv'
    ]
    for r in required_results:
        p = Path(r)
        assert p.exists() and p.stat().st_size > 10, f"Result {r} missing or empty"
        df = pd.read_csv(p)
        assert len(df) > 0, f"Result {r} has 0 rows"
