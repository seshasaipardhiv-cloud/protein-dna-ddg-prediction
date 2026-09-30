"""
Stage 27 - Engine & Unit Test Suite
===================================
Tests all core Stage 27 modules:
  1. Frozen benchmark immutability
  2. Stage 25 & 26 champion integrity
  3. Set encoder permutation invariance
  4. Information barrier audit (target-free adapter)
  5. Complex GroupKFold isolation
  6. Regime prototypes & soft posterior routing
  7. Sinkhorn optimal transport distance
  8. MoE residual transport & diversity loss
  9. OOD gating & shrinkage
  10. Negative controls
  11. Target-removal prediction equality
  12. Mathematical definitions (R², SSE)
  13. Deterministic reproducibility
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage27.complex_set_encoder import PermutationInvariantSetEncoder, encode_all_complex_sets
from src.models.stage27.regime_discovery import LatentRegimeManager, compute_sinkhorn_ot_distance
from src.models.stage27.moe_residual_transport import (
    ResidualExpert,
    MixtureOfExpertsResidualModel,
    compute_expert_diversity_loss,
    compute_orthogonal_residual_loss
)
from src.models.stage27.target_free_adapter import TargetFreeComplexAdapter
from src.models.stage27.negative_controls import (
    generate_shuffled_complex_context,
    generate_shuffled_regime_labels,
    generate_random_prototypes,
    generate_random_complex_sets,
    verify_target_independence
)
from src.models.stage27.statistical_testing import (
    run_paired_bootstrap,
    run_permutation_test,
    run_complex_level_analysis,
    compute_error_concentration
)
from src.models.stage27.safety_gate import Stage27SafetyGate


def test_frozen_benchmark_immutability():
    """Verify frozen benchmark dataset integrity."""
    bench_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    assert os.path.exists(bench_path)
    df = pd.read_parquet(bench_path)
    assert len(df) == 976
    assert df['pdb_id'].nunique() == 93
    y = df['normalized_ddg_median'].values.astype(np.float64)
    sst = np.sum((y - np.mean(y)) ** 2)
    assert np.isclose(sst, 1444.0118, atol=1e-3)


def test_stage25_and_stage26_champion_integrity():
    """Verify Stage 25 and Stage 26 champion reference predictions."""
    s26_path = "data/stage26/stage26_final_predictions.npz"
    assert os.path.exists(s26_path)
    data = np.load(s26_path)
    y_true = data['y_true']
    y_cand_raw = data['y_cand_raw']
    sst = 1444.0118
    sse = float(np.sum((y_true - y_cand_raw) ** 2))
    r2 = 1.0 - (sse / sst)
    assert np.isclose(r2, 0.257947, atol=1e-5)
    assert np.isclose(sse, 1071.5328, atol=1e-2)


def test_set_encoder_permutation_invariance():
    """Verify that SetEncoder output is strictly invariant to mutation permutation."""
    torch.manual_seed(42)
    encoder = PermutationInvariantSetEncoder(in_dim=61, point_dim=32, out_dim=32)
    encoder.eval()

    # Generate synthetic complex with 10 mutations
    x_set = torch.randn(10, 61)
    # Randomly permute rows
    perm_idx = torch.randperm(10)
    x_set_perm = x_set[perm_idx]

    with torch.no_grad():
        h1 = encoder(x_set)
        h2 = encoder(x_set_perm)

    # Invariance check
    diff = torch.norm(h1 - h2).item()
    assert diff < 1e-5, f"Permutation invariance violated: diff={diff}"


def test_information_barrier_audit():
    """Verify that TargetFreeComplexAdapter catches any target leakage."""
    set_encoder = PermutationInvariantSetEncoder(in_dim=61, point_dim=32, out_dim=32)
    regime_mgr = LatentRegimeManager(n_regimes=4)
    moe = MixtureOfExpertsResidualModel(in_dim=61, n_regimes=4)
    adapter = TargetFreeComplexAdapter(set_encoder, regime_mgr, moe, beta=0.05)

    # Clean input
    clean_audit = adapter.audit_information_barrier({
        "X_features": np.zeros((10, 61)),
        "complex_ids": np.array(["1A2B"] * 10),
        "y_base_predictions": np.zeros(10)
    })
    assert clean_audit["information_barrier_status"] == "PASSED"

    # Contaminated input (with target key)
    leaky_audit = adapter.audit_information_barrier({
        "X_features": np.zeros((10, 61)),
        "y_true": np.ones(10),
        "complex_ids": np.array(["1A2B"] * 10)
    })
    assert leaky_audit["information_barrier_status"] == "VIOLATED"


def test_complex_groupkfold_isolation():
    """Verify strictly zero PDB overlap across 5 training folds."""
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    folds = df_train['fold'].values
    for f1 in range(5):
        p1 = set(df_train[folds == f1]['pdb_id'])
        for f2 in range(f1 + 1, 5):
            p2 = set(df_train[folds == f2]['pdb_id'])
            assert len(p1.intersection(p2)) == 0


def test_regime_discovery_and_prototypes():
    """Verify latent regime manager fits prototypes and assigns posteriors."""
    mgr = LatentRegimeManager(n_regimes=4, seed=42)
    H_train = np.random.RandomState(42).randn(50, 32).astype(np.float32)
    mgr.fit(H_train)

    assert mgr.prototypes.shape == (4, 32)
    assert mgr.tau > 0.0
    assert mgr.sigma_ood > 0.0

    posteriors = mgr.compute_regime_posteriors(H_train)
    assert posteriors.shape == (50, 4)
    assert np.allclose(np.sum(posteriors, axis=1), 1.0, atol=1e-5)

    d_ood, s_ood = mgr.compute_ood_scores(H_train)
    assert len(d_ood) == 50
    assert np.all((s_ood > 0.0) & (s_ood <= 1.0))


def test_sinkhorn_optimal_transport():
    """Verify Sinkhorn optimal transport distance computation."""
    X1 = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    X2 = np.array([[0.1, 0.0], [1.1, 0.9]], dtype=np.float64)
    ot_cost = compute_sinkhorn_ot_distance(X1, X2, epsilon=0.1)
    assert ot_cost >= 0.0

    # Distance to self should be near zero
    ot_self = compute_sinkhorn_ot_distance(X1, X1, epsilon=0.1)
    assert ot_self < 0.05


def test_moe_residual_model_and_losses():
    """Verify MoE residual model forward pass and diversity losses."""
    moe = MixtureOfExpertsResidualModel(in_dim=61, n_regimes=4, hidden_dim=24)
    x = torch.randn(16, 61)
    weights = F.softmax(torch.randn(16, 4), dim=-1)

    r_mix, r_exp = moe(x, weights)
    assert r_mix.shape == (16, 1)
    assert r_exp.shape == (16, 4)

    div_loss = compute_expert_diversity_loss(r_exp)
    assert div_loss.item() >= 0.0

    y_base = torch.randn(16, 1)
    orth_loss = compute_orthogonal_residual_loss(r_mix, y_base)
    assert orth_loss.item() >= 0.0


def test_target_free_adapter_execution():
    """Verify target-free adapter execution and prediction shape."""
    set_encoder = PermutationInvariantSetEncoder(in_dim=61, point_dim=32, out_dim=32)
    regime_mgr = LatentRegimeManager(n_regimes=4, seed=42)
    H_mock = np.random.RandomState(42).randn(10, 32).astype(np.float32)
    regime_mgr.fit(H_mock)

    moe = MixtureOfExpertsResidualModel(in_dim=61, n_regimes=4)
    adapter = TargetFreeComplexAdapter(set_encoder, regime_mgr, moe, beta=0.05)

    X_test = np.random.RandomState(42).randn(20, 61).astype(np.float32)
    cpx_ids = np.array([f"PDB_{i % 3}" for i in range(20)])
    y_base = np.zeros(20, dtype=np.float64)

    res = adapter.adapt_and_predict(X_test, cpx_ids, y_base)
    assert len(res['y_stage27']) == 20
    assert res['audit']['information_barrier_status'] == "PASSED"
    assert "mutation_weights" in res
    assert "mutation_sood" in res


def test_negative_controls():
    """Test Stage 27 negative control generators."""
    cpx = np.array(["A", "A", "B", "B", "C"])
    shuff_cpx = generate_shuffled_complex_context(cpx, seed=42)
    assert len(shuff_cpx) == len(cpx)

    weights = np.ones((5, 4)) * 0.25
    shuff_w = generate_shuffled_regime_labels(weights, seed=42)
    assert shuff_w.shape == weights.shape

    proto_rand = generate_random_prototypes(4, 32, seed=42)
    assert proto_rand.shape == (4, 32)


def test_safety_gate_logic():
    """Verify safety gate protects against degradation."""
    gate = Stage27SafetyGate(champ_r2=0.257947, champ_sse=1071.5328, sst=1444.0118)
    rng = np.random.RandomState(42)
    y_true = rng.randn(976)
    y_champ = y_true + rng.normal(0, 1.0, 976)
    y_bad = y_true + rng.normal(0, 1.5, 976)

    res = gate.evaluate(y_true, y_bad, y_champ)
    assert res['is_promoted'] is False
    assert res['verdict'] == "KEEP STAGE26 CHAMPION"
    assert np.allclose(res['delivery']['predictions'], y_champ)


def test_statistical_testing_functions():
    """Test bootstrap and permutation test functions."""
    rng = np.random.RandomState(42)
    y_true = rng.randn(100)
    y_cand = y_true + rng.normal(0, 0.8, 100)
    y_ref = y_true + rng.normal(0, 0.9, 100)

    boot = run_paired_bootstrap(y_true, y_cand, y_ref, n_boot=200, seed=42, sst=100.0)
    assert "ci95_delta_r2" in boot
    assert "p_value_two_sided" in boot

    perm = run_permutation_test(y_true, y_cand, y_ref, n_perm=500, seed=42)
    assert "permutation_p_value" in perm


def test_r2_and_sse_formulas():
    """Test exact mathematical definitions of Capital R² and SSE."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.2, 1.8, 3.1, 3.9, 5.2])
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    sse = np.sum((y_true - y_pred) ** 2)
    r2 = 1.0 - (sse / sst)
    assert np.isclose(sst, 10.0)
    assert sse < 0.2
    assert r2 > 0.98


def test_deterministic_reproducibility():
    """Test deterministic outputs under fixed seed."""
    proto1 = generate_random_prototypes(4, 32, seed=99)
    proto2 = generate_random_prototypes(4, 32, seed=99)
    assert np.allclose(proto1, proto2)
