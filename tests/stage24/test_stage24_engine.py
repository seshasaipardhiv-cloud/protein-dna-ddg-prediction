"""
Stage 24 - Test Suite
=====================
Validates all Stage 24 core mechanisms, mathematical invariants,
zero benchmark leakage, and safety gate logic.
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage24.pairwise_architectures import (
    ProteinPairwiseEncoder,
    DNAPairwiseEncoder,
    SharedPairwiseEncoder,
    compute_pairwise_ranking_loss
)
from src.models.stage24.rank_normalizer import PairwiseRankNormalizer
from src.models.stage24.hierarchical_pooling import (
    fit_global_alpha_ols,
    fit_global_alpha_huber,
    fit_global_alpha_weighted,
    HierarchicalPartialPooler,
    Stage24SafetyGate
)
from src.models.stage24.negative_controls import (
    generate_shuffled_signal,
    generate_random_matched_correction,
    generate_swapped_partner_correction,
    generate_random_partner_alphas
)
from src.models.stage24.statistical_testing import (
    run_paired_bootstrap,
    run_permutation_test,
    run_complex_level_analysis,
    compute_protein_dna_subgroups,
    compute_error_concentration
)


def test_benchmark_immutability():
    """Verify frozen zero-shot benchmark dataset properties."""
    bench_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    assert os.path.exists(bench_path), "Benchmark dataset missing!"
    df = pd.read_parquet(bench_path)
    assert len(df) == 976, f"Expected 976 mutations, got {len(df)}"
    assert df['pdb_id'].nunique() == 93, f"Expected 93 unseen complexes, got {df['pdb_id'].nunique()}"

    y = df['normalized_ddg_median'].values.astype(np.float64)
    sst = np.sum((y - np.mean(y)) ** 2)
    assert np.isclose(sst, 1444.0118, atol=1e-3), f"Expected SST ~ 1444.0118, got {sst:.4f}"


def test_champion_integrity():
    """Verify Stage 21 working champion metrics."""
    data = np.load("data/stage23/stage23_final_predictions.npz")
    y_true = data['y_true']
    y_s21_015 = data['y_s21_champ']

    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse = float(np.sum((y_true - y_s21_015) ** 2))
    r2 = 1.0 - (sse / sst)

    assert np.isclose(r2, 0.257009, atol=1e-5), f"Expected R² ~ 0.257009, got {r2:.6f}"
    assert np.isclose(sse, 1072.8873, atol=1e-2), f"Expected SSE ~ 1072.8873, got {sse:.4f}"


def test_protein_dna_label_integrity():
    """Verify mutation type labels are valid and mutually exclusive."""
    pool_path = "data/unified_2026/canonical_clean_train_pool.parquet"
    assert os.path.exists(pool_path)
    df = pd.read_parquet(pool_path)
    assert len(df) == 1300
    assert 'mutation_class' in df.columns
    counts = df['mutation_class'].value_counts().to_dict()
    assert counts.get('protein', 0) == 850
    assert counts.get('dna', 0) == 450


def test_pairwise_architectures_forward():
    """Test forward and encode passes for all three pairwise architectures."""
    torch.manual_seed(42)
    x_sample = torch.randn(8, 78)
    x_other = torch.randn(8, 78)

    # 1. Protein encoder
    prot_model = ProteinPairwiseEncoder(in_dim=78, hidden_dim=64)
    h_p, z_p, sign_p = prot_model.encode(x_sample)
    assert h_p.shape == (8, 64)
    assert z_p.shape == (8, 1)
    assert sign_p.shape == (8, 3)

    p_ij, d_hat, _, _, _, _ = prot_model(x_sample, x_other)
    assert p_ij.shape == (8, 1)
    assert d_hat.shape == (8, 1)

    # 2. DNA encoder
    dna_model = DNAPairwiseEncoder(in_dim=78, hidden_dim=64)
    h_d, z_d, sign_d = dna_model.encode(x_sample)
    assert h_d.shape == (8, 64)
    assert z_d.shape == (8, 1)

    # 3. Shared encoder
    shared_model = SharedPairwiseEncoder(in_dim=78, hidden_dim=64)
    h_s, z_s, sign_s = shared_model.encode(x_sample)
    assert h_s.shape == (8, 64)
    assert z_s.shape == (8, 1)

    # Loss check
    loss = compute_pairwise_ranking_loss(
        p_ij, d_hat,
        torch.ones(8), torch.zeros(8)
    )
    assert loss.item() > 0.0


def test_rank_normalizer_all_modes():
    """Test all normalization modes and verify zero leakage."""
    rng = np.random.RandomState(42)
    p_train = rng.normal(0.5, 1.2, size=200)
    p_test = rng.normal(0.6, 1.1, size=50)

    for mode in ['raw', 'zscore', 'robust_zscore', 'percentile', 'normal_score']:
        normer = PairwiseRankNormalizer(method=mode)
        p_tr_norm = normer.fit_transform(p_train)
        p_te_norm = normer.transform(p_test)

        assert p_tr_norm.shape == p_train.shape
        assert p_te_norm.shape == p_test.shape

        if mode == 'raw':
            assert np.allclose(p_tr_norm, p_train)
        elif mode == 'zscore':
            assert np.isclose(np.mean(p_tr_norm), 0.0, atol=1e-5)
            assert np.isclose(np.std(p_tr_norm), 1.0, atol=1e-5)
        elif mode == 'percentile':
            assert np.all(p_tr_norm >= 0.0) and np.all(p_tr_norm <= 1.0)
            assert np.all(p_te_norm >= 0.0) and np.all(p_te_norm <= 1.0)
        elif mode == 'normal_score':
            assert np.all(np.isfinite(p_tr_norm))
            assert np.all(np.isfinite(p_te_norm))


def test_normalization_leakage_isolation():
    """Verify that adding extreme test points does not alter the training reference distribution."""
    rng = np.random.RandomState(42)
    p_train = rng.normal(0.0, 1.0, size=100)
    normer = PairwiseRankNormalizer(method='percentile').fit(p_train)

    ref_len = len(normer.ref_values)
    assert ref_len == 100

    extreme_test = np.array([1000.0, -1000.0])
    trans = normer.transform(extreme_test)
    assert trans[0] > 0.98 and trans[1] < 0.02
    assert len(normer.ref_values) == 100  # unpolluted


def test_global_alpha_estimation_math():
    """Test OLS alpha estimation against closed form."""
    rng = np.random.RandomState(42)
    p = rng.normal(0.0, 1.0, size=500)
    true_alpha = 0.12
    residuals = true_alpha * p + rng.normal(0.0, 0.2, size=500)

    est_alpha = fit_global_alpha_ols(p, residuals, clip_min=0.0, clip_max=0.30)
    assert np.isclose(est_alpha, true_alpha, atol=0.03)

    huber_alpha = fit_global_alpha_huber(p, residuals, delta=1.35, clip_min=0.0, clip_max=0.30)
    assert np.isclose(huber_alpha, true_alpha, atol=0.03)


def test_hierarchical_pooling_shrinkage():
    """Test partial pooling shrinks estimates toward global prior."""
    pooler = HierarchicalPartialPooler(alpha_prior_mean=0.10, alpha_prior_var=0.04, tau2=0.005)

    alpha_p_noisy = 0.25
    var_p = 0.04  # high noise
    alpha_d_noisy = 0.02
    var_d = 0.04  # high noise

    # Partial pooling should pull alpha_p downwards toward ~0.10 and alpha_d upwards toward ~0.10
    a_p, a_d, a_g = pooler.pool(alpha_p_noisy, var_p, alpha_d_noisy, var_d, mode='partial_pooling')
    assert a_p < alpha_p_noisy, "Alpha P should shrink downwards toward prior"
    assert a_d > alpha_d_noisy, "Alpha D should shrink upwards toward prior"

    # Complete pooling should make both equal to a_g
    a_p_c, a_d_c, a_g_c = pooler.pool(alpha_p_noisy, var_p, alpha_d_noisy, var_d, mode='complete_pooling')
    assert np.isclose(a_p_c, a_d_c) and np.isclose(a_p_c, a_g_c)


def test_safety_gate_logic():
    """Verify safety gate rejects inferior model and preserves champion."""
    gate = Stage24SafetyGate(champ_r2=0.257009, champ_sse=1072.8873, sst=1444.0118)

    y_true = np.random.RandomState(42).normal(0.0, 1.0, size=976)
    # Model that performs worse than champion
    y_bad = y_true + np.random.RandomState(43).normal(0.0, 1.5, size=976)
    y_champ = y_true + np.random.RandomState(44).normal(0.0, 1.0, size=976)

    res = gate.evaluate(y_true, y_bad, y_champ)
    assert res['verdict'] == "KEEP STAGE21 CHAMPION"
    assert res['is_promoted'] is False
    assert np.allclose(res['delivery_predictions'], y_champ)


def test_negative_controls():
    """Verify negative control transformations behave correctly."""
    p_orig = np.arange(100, dtype=np.float32)
    p_shuff = generate_shuffled_signal(p_orig, seed=42)
    assert not np.allclose(p_orig, p_shuff)
    assert np.isclose(np.mean(p_orig), np.mean(p_shuff))

    noise = generate_random_matched_correction(p_orig, seed=42)
    assert noise.shape == p_orig.shape

    a_p, a_d = generate_random_partner_alphas(seed=42)
    assert 0.0 <= a_p <= 0.30
    assert 0.0 <= a_d <= 0.30


def test_bootstrap_permutation_correctness():
    """Verify paired bootstrap and permutation test functions."""
    rng = np.random.RandomState(42)
    y_true = rng.normal(0.0, 1.0, size=100)
    y_cand = y_true + rng.normal(0.0, 0.8, size=100)
    y_ref = y_true + rng.normal(0.0, 0.9, size=100)

    boot_res = run_paired_bootstrap(y_true, y_cand, y_ref, n_boot=200, seed=42, sst=100.0)
    assert "ci95_delta_r2" in boot_res
    assert len(boot_res["ci95_delta_r2"]) == 2
    assert "p_value_two_sided" in boot_res

    perm_res = run_permutation_test(y_true, y_cand, y_ref, n_perm=500, seed=42)
    assert "permutation_p_value" in perm_res
    assert 0.0 <= perm_res["permutation_p_value"] <= 1.0


def test_deterministic_reproducibility():
    """Verify repeated calls with same seed yield identical outputs."""
    p = np.linspace(-2.0, 2.0, 50)
    shuff1 = generate_shuffled_signal(p, seed=99)
    shuff2 = generate_shuffled_signal(p, seed=99)
    assert np.allclose(shuff1, shuff2)
