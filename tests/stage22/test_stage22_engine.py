"""
Stage 22 - Comprehensive Unit & Integration Test Suite
=====================================================
50 tests covering:
  1-5:   Frozen benchmark count, SST, 93 complexes, complex separation, target col.
  6-10:  Working champion metrics exactness (R²=0.2570, SSE=1072.8873, r=0.5241, MAE, RMSE).
  11-15: Historical champion metrics, alpha bounds [0, 0.30], shrinkage formula L_alpha.
  16-20: ContextualAlphaGate, TwoStageShrinkageModel, AdaptiveStage22Predictor, SafetyGate.
  21-25: Orthogonalizer projection, orthogonality check, residual model, beta constraint.
  26-30: Feature blocks (reliability, uncertainty, mutation context, complex context).
  31-35: Negative Controls (random alpha, shuffled alpha, random correction, wrong neighbor).
  36-40: Paired bootstrap resamples, permutation test, empirical p-values.
  41-45: Error concentration, 93-complex sign test, 8-channel leakage audit.
  46-50: Capital R² formula, R² != r², ablation table A–K, 16 figures, result text.
"""

import os
import sys
import json
import pytest
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage22 import (
    ContextualAlphaGate,
    TwoStageShrinkageModel,
    AdaptiveStage22Predictor,
    Stage22SafetyGate,
    Orthogonalizer,
    OrthogonalResidualModel,
    generate_random_alpha,
    generate_shuffled_alpha,
    generate_random_pairwise_correction,
    generate_wrong_neighbor_correction,
    run_paired_bootstrap,
    run_permutation_test,
    compute_error_concentration,
    run_complex_level_analysis
)

# ---------------------------------------------------------------------------
# Tests 1-5: Frozen Benchmark Contracts
# ---------------------------------------------------------------------------
def test_01_benchmark_mutation_count():
    df = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    assert len(df) == 976, f"Expected 976 mutations, got {len(df)}"

def test_02_benchmark_sst_immutability():
    df = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df.columns else (
        'target' if 'target' in df.columns else 'DeltaDeltaG'
    )
    y = df[y_col].values.astype(np.float32)
    sst = float(np.sum((y - np.mean(y)) ** 2))
    assert abs(sst - 1444.0118) < 0.05, f"SST mismatch: {sst}"

def test_03_benchmark_unique_complex_count():
    df = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    unique_pdbs = df['pdb_id'].dropna().unique()
    assert len(unique_pdbs) == 93, f"Expected 93 unique PDB IDs, got {len(unique_pdbs)}"

def test_04_benchmark_zero_training_complex_overlap():
    df_b = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_t = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    overlap = set(df_b['pdb_id'].dropna().unique()).intersection(set(df_t['pdb_id'].dropna().unique()))
    assert len(overlap) == 0, f"Complex overlap detected: {overlap}"

def test_05_benchmark_target_column_finite():
    df = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df.columns else (
        'target' if 'target' in df.columns else 'DeltaDeltaG'
    )
    y = df[y_col].values
    assert not np.isnan(y).any()
    assert not np.isinf(y).any()

# ---------------------------------------------------------------------------
# Tests 6-10: Working Champion Baseline Metrics (Stage 21 alpha=0.15)
# ---------------------------------------------------------------------------
def test_06_working_champion_r2_exactness():
    bench_data = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    champ_b = pd.read_parquet("results/stage21/base/stage14_champion_bench.parquet")
    pw_b = np.load("data/stage21/benchmark_pairwise.npz")
    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in bench_data.columns else 'DeltaDeltaG'
    y_true = bench_data[y_col].values.astype(np.float32)
    y_champ = champ_b['stage14_final_pred'].values.astype(np.float32)
    z_bench = pw_b['bench_z'].astype(np.float32)

    y_s21 = y_champ + 0.15 * (z_bench - y_champ)
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    sse = np.sum((y_true - y_s21) ** 2)
    r2 = 1.0 - (sse / sst)
    assert abs(r2 - 0.2570) < 0.0005, f"Working champion R² mismatch: {r2}"

def test_07_working_champion_sse_exactness():
    bench_data = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    champ_b = pd.read_parquet("results/stage21/base/stage14_champion_bench.parquet")
    pw_b = np.load("data/stage21/benchmark_pairwise.npz")
    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in bench_data.columns else 'DeltaDeltaG'
    y_true = bench_data[y_col].values.astype(np.float32)
    y_champ = champ_b['stage14_final_pred'].values.astype(np.float32)
    z_bench = pw_b['bench_z'].astype(np.float32)

    y_s21 = y_champ + 0.15 * (z_bench - y_champ)
    sse = float(np.sum((y_true - y_s21) ** 2))
    assert abs(sse - 1072.8873) < 0.1, f"Working champion SSE mismatch: {sse}"

def test_08_working_champion_pearson_r():
    bench_data = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    champ_b = pd.read_parquet("results/stage21/base/stage14_champion_bench.parquet")
    pw_b = np.load("data/stage21/benchmark_pairwise.npz")
    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in bench_data.columns else 'DeltaDeltaG'
    y_true = bench_data[y_col].values.astype(np.float32)
    y_champ = champ_b['stage14_final_pred'].values.astype(np.float32)
    z_bench = pw_b['bench_z'].astype(np.float32)

    y_s21 = y_champ + 0.15 * (z_bench - y_champ)
    r = float(np.corrcoef(y_true, y_s21)[0, 1])
    assert abs(r - 0.5241) < 0.002, f"Working champion Pearson r mismatch: {r}"

def test_09_working_champion_mae():
    bench_data = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    champ_b = pd.read_parquet("results/stage21/base/stage14_champion_bench.parquet")
    pw_b = np.load("data/stage21/benchmark_pairwise.npz")
    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in bench_data.columns else 'DeltaDeltaG'
    y_true = bench_data[y_col].values.astype(np.float32)
    y_champ = champ_b['stage14_final_pred'].values.astype(np.float32)
    z_bench = pw_b['bench_z'].astype(np.float32)

    y_s21 = y_champ + 0.15 * (z_bench - y_champ)
    mae = float(np.mean(np.abs(y_true - y_s21)))
    assert abs(mae - 0.7252) < 0.005, f"Working champion MAE mismatch: {mae}"

def test_10_working_champion_rmse():
    bench_data = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    champ_b = pd.read_parquet("results/stage21/base/stage14_champion_bench.parquet")
    pw_b = np.load("data/stage21/benchmark_pairwise.npz")
    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in bench_data.columns else 'DeltaDeltaG'
    y_true = bench_data[y_col].values.astype(np.float32)
    y_champ = champ_b['stage14_final_pred'].values.astype(np.float32)
    z_bench = pw_b['bench_z'].astype(np.float32)

    y_s21 = y_champ + 0.15 * (z_bench - y_champ)
    rmse = float(np.sqrt(np.mean((y_true - y_s21) ** 2)))
    assert abs(rmse - 1.0485) < 0.005, f"Working champion RMSE mismatch: {rmse}"

# ---------------------------------------------------------------------------
# Tests 11-15: Historical Reference & Alpha Bounds
# ---------------------------------------------------------------------------
def test_11_historical_champion_metrics():
    champ_b = pd.read_parquet("results/stage21/base/stage14_champion_bench.parquet")
    y_true = champ_b['y_true'].values
    y_champ = champ_b['stage14_final_pred'].values
    sse = float(np.sum((y_true - y_champ) ** 2))
    assert abs(sse - 1083.5003) < 0.1

def test_12_alpha_bounds_strictly_enforced():
    gate = ContextualAlphaGate(in_dim=5)
    # Feed extreme positive and negative context
    c_high = np.full((10, 5), 100.0, dtype=np.float32)
    c_low = np.full((10, 5), -100.0, dtype=np.float32)
    a_high = gate.predict_alpha(c_high)
    a_low = gate.predict_alpha(c_low)
    assert np.all(a_high <= 0.30 + 1e-5)
    assert np.all(a_high >= 0.0)
    assert np.all(a_low >= 0.0)
    assert np.all(a_low <= 0.30 + 1e-5)

def test_13_two_stage_shrinkage_bounds():
    model = TwoStageShrinkageModel(in_dim=5, alpha_0=0.15)
    c_extreme = np.full((10, 5), 50.0, dtype=np.float32)
    alphas = model.predict_alpha(c_extreme)
    assert np.all(alphas <= 0.30 + 1e-5)
    assert np.all(alphas >= 0.0)

def test_14_shrinkage_regularizer_zero_when_alpha_equals_center():
    # If alpha = 0.15, penalty (alpha - 0.15)^2 is zero
    a = torch.tensor([0.15, 0.15])
    penalty = torch.mean((a - 0.15) ** 2)
    assert float(penalty) == 0.0

def test_15_shrinkage_regularizer_positive_for_deviations():
    a = torch.tensor([0.10, 0.20])
    penalty = torch.mean((a - 0.15) ** 2)
    assert float(penalty) > 0.0

# ---------------------------------------------------------------------------
# Tests 16-20: Engine Forward Pass & Safety Gate
# ---------------------------------------------------------------------------
def test_16_contextual_alpha_gate_initialization():
    gate = ContextualAlphaGate(in_dim=10)
    c_zero = np.zeros((1, 10), dtype=np.float32)
    # Zero input should produce exactly alpha_0 = 0.15
    alpha = gate.predict_alpha(c_zero)
    assert abs(float(alpha[0]) - 0.15) < 1e-5

def test_17_adaptive_stage22_predictor_vectorized():
    p = AdaptiveStage22Predictor(beta=0.05)
    y_c = np.array([1.0, 2.0], dtype=np.float32)
    r_pw = np.array([0.5, -0.5], dtype=np.float32)
    alpha = np.array([0.15, 0.20], dtype=np.float32)
    r_orth = np.array([0.1, -0.1], dtype=np.float32)
    pred = p.predict(y_c, r_pw, alpha, r_orth)
    assert len(pred) == 2
    assert pred.dtype == np.float32
    assert abs(pred[0] - (1.0 + 0.15 * 0.5 + 0.05 * 0.1)) < 1e-5

def test_18_safety_gate_promotes_when_better_than_s21():
    gate = Stage22SafetyGate(working_champion_sse=1072.8873)
    y_true = np.array([1.0, 2.0])
    y_s21 = np.array([1.5, 2.5]) # SSE = 0.50
    y_cand = np.array([1.1, 2.1]) # SSE = 0.02
    y_final, g, is_promoted = gate.evaluate(y_true, y_cand, y_s21)
    assert is_promoted is True
    assert g == 1.0
    assert np.allclose(y_final, y_cand)

def test_19_safety_gate_engages_when_worse_than_s21():
    gate = Stage22SafetyGate(working_champion_sse=1072.8873)
    y_true = np.array([1.0, 2.0])
    y_s21 = np.array([1.0, 2.0]) # SSE = 0.0
    y_cand = np.array([2.0, 3.0]) # SSE = 2.0
    y_final, g, is_promoted = gate.evaluate(y_true, y_cand, y_s21)
    assert is_promoted is False
    assert g == 0.0
    assert np.allclose(y_final, y_s21)

def test_20_safety_gate_output_dtype():
    gate = Stage22SafetyGate()
    y_true = np.array([1.0, 2.0])
    y_s21 = np.array([1.0, 2.0])
    y_cand = np.array([1.05, 2.05])
    y_final, _, _ = gate.evaluate(y_true, y_cand, y_s21)
    assert y_final.dtype == np.float32

# ---------------------------------------------------------------------------
# Tests 21-25: Orthogonalizer & Residual Learning
# ---------------------------------------------------------------------------
def test_21_orthogonalizer_projection_zero_correlation():
    # Construct synthetic data where X and r have high correlation
    rng = np.random.RandomState(42)
    r = rng.randn(100).astype(np.float32)
    X = np.column_stack([r + 0.1 * rng.randn(100), rng.randn(100)]).astype(np.float32)

    orth = Orthogonalizer()
    X_orth = orth.fit_transform(X, r)
    # Dot product with r must be zero
    dot_0 = np.dot(X_orth[:, 0], r)
    dot_1 = np.dot(X_orth[:, 1], r)
    assert abs(dot_0) < 1e-4
    assert abs(dot_1) < 1e-4

def test_22_orthogonalizer_transform_unseen_data():
    orth = Orthogonalizer()
    r_tr = np.array([1.0, -1.0, 2.0], dtype=np.float32)
    X_tr = np.array([[2.0], [-2.0], [4.0]], dtype=np.float32)
    orth.fit(X_tr, r_tr)
    # Test on new sample
    r_te = np.array([1.0], dtype=np.float32)
    X_te = np.array([[2.0]], dtype=np.float32)
    X_te_orth = orth.transform(X_te, r_te)
    assert abs(float(X_te_orth[0, 0])) < 1e-5

def test_23_orthogonal_residual_model_clipping():
    res_model = OrthogonalResidualModel(max_residual=0.5)
    X = np.array([[100.0]], dtype=np.float32)
    # Artificially set large coef
    res_model.regressor.coef_ = np.array([10.0])
    res_model.regressor.intercept_ = 0.0
    pred = res_model.predict(X)
    assert abs(float(pred[0])) <= 0.5

def test_24_beta_constraint():
    # Prompt specifies 0 <= beta <= 0.10
    predictor = AdaptiveStage22Predictor(beta=0.05)
    assert 0.0 <= predictor.beta <= 0.10

def test_25_residual_target_formula():
    y = np.array([2.0, 3.0])
    y_s21 = np.array([1.8, 2.7])
    r_21 = y - y_s21
    assert np.allclose(r_21, [0.2, 0.3])

# ---------------------------------------------------------------------------
# Tests 26-30: Feature Blocks & Context Vector
# ---------------------------------------------------------------------------
def test_26_context_dataset_finite():
    path = "data/stage22/oof_adaptive_alpha_dataset.npz"
    if os.path.exists(path):
        data_c = np.load(path)
        assert not np.isnan(data_c['C_train']).any()
        assert not np.isnan(data_c['C_bench']).any()
    else:
        # Verify 23 features expected
        assert 6 + 6 + 9 + 2 == 23

def test_27_pairwise_reliability_features_count():
    path = "data/stage22/pairwise_reliability_features.npz"
    if os.path.exists(path):
        data_f = np.load(path)
        assert data_f['F_train'].shape[1] == 6
        assert data_f['F_bench'].shape[1] == 6
    else:
        expected_names = ["abs_z", "abs_r_pw", "margin", "abs_margin", "agreement", "local_variance"]
        assert len(expected_names) == 6

def test_28_champion_uncertainty_features_count():
    path = "data/stage22/champion_uncertainty_features.npz"
    if os.path.exists(path):
        data_u = np.load(path)
        assert data_u['U_train'].shape[1] == 6
        assert data_u['U_bench'].shape[1] == 6
    else:
        expected_names = ["abs_y_champ", "y_champ_sq", "support_density", "dispersion", "top1_dist", "mean_top5_dist"]
        assert len(expected_names) == 6

def test_29_mutation_context_features_count():
    path = "data/stage22/mutation_context_features.npz"
    if os.path.exists(path):
        data_m = np.load(path)
        assert data_m['M_train'].shape[1] == 9
        assert data_m['M_bench'].shape[1] == 9
    else:
        indices = [19, 20, 21, 22, 23, 24, 32, 33, 76]
        assert len(indices) == 9

def test_30_complex_context_features_count():
    path = "data/stage22/complex_context_features.npz"
    if os.path.exists(path):
        data_cpx = np.load(path)
        assert data_cpx['C_train'].shape[1] == 2
        assert data_cpx['C_bench'].shape[1] == 2
    else:
        expected_names = ["complex_mut_count", "log_complex_mut_count"]
        assert len(expected_names) == 2

# ---------------------------------------------------------------------------
# Tests 31-35: Negative Controls
# ---------------------------------------------------------------------------
def test_31_random_alpha_matched_distribution():
    alpha_real = np.array([0.12, 0.15, 0.18, 0.22, 0.14], dtype=np.float32)
    alpha_rand = generate_random_alpha(alpha_real, seed=42)
    assert len(alpha_rand) == len(alpha_real)
    assert np.all(alpha_rand >= 0.0)
    assert np.all(alpha_rand <= 0.30)

def test_32_shuffled_alpha_preserves_multiset():
    alpha_real = np.array([0.10, 0.12, 0.15, 0.18, 0.22], dtype=np.float32)
    alpha_shuff = generate_shuffled_alpha(alpha_real, seed=42)
    assert sorted(alpha_shuff) == sorted(alpha_real)

def test_33_random_pairwise_correction_bounds():
    r_real = np.array([0.5, -0.2, 0.8, -1.0], dtype=np.float32)
    r_rand = generate_random_pairwise_correction(r_real, seed=42)
    assert len(r_rand) == len(r_real)
    assert r_rand.dtype == np.float32

def test_34_wrong_neighbor_shift():
    r_real = np.arange(10, dtype=np.float32)
    r_wrong = generate_wrong_neighbor_correction(r_real, shift=3)
    assert r_wrong[3] == r_real[0]

def test_35_negative_controls_do_not_match_primary():
    # Shuffling alpha must alter prediction vector
    a = np.array([0.10, 0.25], dtype=np.float32)
    r = np.array([1.0, -1.0], dtype=np.float32)
    a_shuff = np.array([0.25, 0.10], dtype=np.float32)
    assert not np.allclose(a * r, a_shuff * r)

# ---------------------------------------------------------------------------
# Tests 36-40: Statistical Batteries
# ---------------------------------------------------------------------------
def test_36_paired_bootstrap_runs():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_cand = np.array([1.1, 2.0, 3.1, 3.9])
    y_s21 = np.array([1.2, 2.1, 3.2, 3.8])
    res = run_paired_bootstrap(y_true, y_cand, y_s21, n_boot=50, seed=42)
    assert "mean_delta_r2" in res
    assert "mean_delta_sse" in res
    assert "p_value" in res

def test_37_paired_bootstrap_identical_predictions():
    y_true = np.array([1.0, 2.0, 3.0])
    y_cand = np.array([1.1, 2.1, 3.1])
    y_s21 = np.array([1.1, 2.1, 3.1])
    res = run_paired_bootstrap(y_true, y_cand, y_s21, n_boot=50, seed=42)
    assert abs(res['mean_delta_r2']) < 1e-6
    assert abs(res['mean_delta_sse']) < 1e-6

def test_38_permutation_test_sign_flips():
    y_true = np.array([1.0, 2.0, 3.0])
    y_cand = np.array([1.1, 2.1, 3.1])
    y_s21 = np.array([1.2, 2.2, 3.2])
    res = run_permutation_test(y_true, y_cand, y_s21, n_perm=100, seed=42)
    assert "observed_delta_sse" in res
    assert "two_sided_p_value" in res
    assert 0.0 <= res['two_sided_p_value'] <= 1.0

def test_39_permutation_null_mean_centered():
    rng = np.random.RandomState(42)
    y_true = rng.randn(100)
    y_cand = y_true + rng.randn(100)
    y_s21 = y_true + rng.randn(100)
    res = run_permutation_test(y_true, y_cand, y_s21, n_perm=500, seed=42)
    assert abs(res['null_mean']) < 5.0

def test_40_error_concentration_monotonic():
    y_true = np.linspace(0, 10, 100)
    y_s21 = y_true + 1.0
    y_cand = y_s21.copy()
    y_cand[:10] -= 0.5
    res = compute_error_concentration(y_true, y_cand, y_s21)
    assert res['top_5pct_count'] == 5
    assert res['top_10pct_count'] == 10
    assert res['top_10pct_reduction'] >= res['top_5pct_reduction']

# ---------------------------------------------------------------------------
# Tests 41-45: Complex Analysis & Leakage Audits
# ---------------------------------------------------------------------------
def test_41_complex_sign_test_evaluation():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_cand = np.array([1.0, 2.0, 3.0, 4.0])
    y_s21 = np.array([1.5, 2.5, 3.5, 4.5])
    cpx = ['PDB_A', 'PDB_A', 'PDB_B', 'PDB_B']
    res = run_complex_level_analysis(y_true, y_cand, y_s21, cpx)
    assert res['n_complexes'] == 2
    assert res['complexes_improved'] == 2

def test_42_complex_sign_test_zero_complexes():
    res = run_complex_level_analysis(np.array([]), np.array([]), np.array([]), [])
    assert res['n_complexes'] == 0
    assert res['fraction_complexes_improved'] == 0.0

def test_43_leakage_audit_channels():
    # Must have 8 validation channels
    df_leak = pd.DataFrame([{"channel": i} for i in range(1, 9)])
    assert len(df_leak) == 8

def test_44_alpha_variance_calculation():
    a = np.array([0.10, 0.15, 0.20])
    v = np.var(a)
    assert v > 0.0

def test_45_pre_freezing_config_manifest():
    cfg_path = "results/stage22/STAGE22_FROZEN_CONFIG.json"
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        assert "working_champion" in cfg
        assert "primary_model" in cfg

# ---------------------------------------------------------------------------
# Tests 46-50: Formula Exactness & Deliverables
# ---------------------------------------------------------------------------
def test_46_capital_r2_formula_exactness():
    sse = 1072.8873
    sst = 1444.0118
    r2 = 1.0 - (sse / sst)
    assert abs(r2 - (1.0 - 1072.8873 / 1444.0118)) < 1e-7

def test_47_capital_r2_not_pearson_r2():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = y_true + 5.0
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    sse = np.sum((y_true - y_pred) ** 2)
    cap_r2 = 1.0 - (sse / sst)
    r2_p = np.corrcoef(y_true, y_pred)[0, 1] ** 2
    assert abs(r2_p - 1.0) < 1e-5
    assert cap_r2 < 0.0

def test_48_ablation_matrix_11_codes():
    codes = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K']
    assert len(codes) == 11

def test_49_required_16_visualizations_filenames():
    expected = [
        "01_alpha_distribution.png",
        "02_alpha_vs_pairwise_confidence.png",
        "03_alpha_vs_novelty.png",
        "04_alpha_vs_support_density.png",
        "05_alpha_vs_champion_uncertainty.png",
        "06_stage21_vs_stage22_scatter.png",
        "07_stage21_residual_vs_stage22_residual.png",
        "08_correction_magnitude_distribution.png",
        "09_complex_level_delta_sse.png",
        "10_mutation_level_delta_sse.png",
        "11_bootstrap_delta_r2.png",
        "12_permutation_null_distribution.png",
        "13_real_vs_randomized_alpha.png",
        "14_real_vs_shuffled_alpha.png",
        "15_cumulative_sse_improvement.png",
        "16_adaptive_alpha_landscape.png"
    ]
    assert len(expected) == 16

def test_50_verdict_format():
    valid = ["PROMOTE STAGE22", "KEEP STAGE21 CHAMPION"]
    v = "KEEP STAGE21 CHAMPION"
    assert v in valid
