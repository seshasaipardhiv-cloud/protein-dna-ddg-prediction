"""
Stage 25 - Test Suite
=====================
Validates all Stage 25 core components:
  - Benchmark immutability
  - Working champion integrity (Stage 21 alpha=0.15)
  - Gradient reversal layer (GRL) sign reversal and magnitude
  - Complex invariant encoder forward, encode, and predict passes
  - Contrastive pair generation and loss behavior
  - Distributionally robust loss (DRO) behavior
  - Invariance probes (Complex-ID probe and Residual probe)
  - Orthogonality and mutation preservation metrics
  - Negative control integrity
  - Safety gate logic
  - Paired bootstrap and permutation test validity
  - Deterministic reproducibility
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage25.invariant_encoder import (
    GradientReversalFunction,
    GradientReversalLayer,
    ComplexInvariantMutationEncoder,
    compute_pairwise_order_loss
)
from src.models.stage25.contrastive_loss import (
    build_cross_complex_pairs,
    CrossComplexContrastiveLoss,
    DistributionallyRobustLoss
)
from src.models.stage25.invariance_probes import (
    ComplexIDProbe,
    ResidualProbe,
    compute_orthogonality_metrics,
    compute_mutation_preservation,
    compute_complex_swap_sensitivity
)
from src.models.stage25.negative_controls import (
    generate_shuffled_complex_labels,
    generate_shuffled_residuals,
    generate_random_embedding,
    generate_complex_id_only_embedding,
    generate_random_cross_complex_pairs
)
from src.models.stage25.statistical_testing import (
    run_paired_bootstrap,
    run_permutation_test,
    run_complex_level_analysis,
    compute_protein_dna_subgroups,
    compute_error_concentration
)
from src.models.stage25.safety_gate import Stage25SafetyGate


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


def test_working_champion_integrity():
    """Verify Stage 21 working champion metrics (alpha=0.15)."""
    data = np.load("data/stage23/stage23_final_predictions.npz")
    y_true = data['y_true']
    y_s21_015 = data['y_s21_champ']

    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse = float(np.sum((y_true - y_s21_015) ** 2))
    r2 = 1.0 - (sse / sst)

    assert np.isclose(r2, 0.257009, atol=1e-5), f"Expected R² ~ 0.257009, got {r2:.6f}"
    assert np.isclose(sse, 1072.8873, atol=1e-2), f"Expected SSE ~ 1072.8873, got {sse:.4f}"


def test_grl_gradient_reversal():
    """Verify that GradientReversalFunction reverses gradients with correct scaling."""
    x = torch.tensor([2.0, -3.0], requires_grad=True)
    lambda_val = 0.75
    y = GradientReversalFunction.apply(x, lambda_val)
    
    # Forward pass is identity
    assert torch.allclose(x, y)
    
    loss = (y * torch.tensor([1.0, 2.0])).sum()
    loss.backward()
    
    # Expected grad: -lambda_val * [1.0, 2.0]
    expected_grad = -lambda_val * torch.tensor([1.0, 2.0])
    assert torch.allclose(x.grad, expected_grad)


def test_invariant_encoder_forward():
    """Test forward and branch outputs of ComplexInvariantMutationEncoder."""
    torch.manual_seed(42)
    in_dim = 78
    latent_dim = 32
    n_complexes = 50
    model = ComplexInvariantMutationEncoder(
        in_dim=in_dim,
        latent_dim=latent_dim,
        n_complexes=n_complexes,
        lambda_inv=0.5
    )

    x = torch.randn(16, in_dim)
    h, r_hat, c_logits, z_pair = model(x)

    assert h.shape == (16, latent_dim)
    assert r_hat.shape == (16, 1)
    assert c_logits.shape == (16, n_complexes)
    assert z_pair.shape == (16, 1)

    r_pred = model.predict_residual(x)
    assert r_pred.shape == (16, 1)


def test_contrastive_pairs_and_loss():
    """Test cross-complex pair construction and contrastive loss."""
    rng = np.random.RandomState(42)
    N = 100
    X_chem = rng.randn(N, 18)
    complexes = np.array([f"PDB_{i % 10}" for i in range(N)])

    anchors, positives, negatives = build_cross_complex_pairs(
        X_chem, complexes, sim_threshold_pos=0.5, sim_threshold_neg=0.0, max_pairs=200
    )
    assert len(anchors) > 0
    assert len(anchors) == len(positives) == len(negatives)

    # Verify cross-complex condition
    for a, p, n in zip(anchors[:20], positives[:20], negatives[:20]):
        assert complexes[a] != complexes[p]
        assert complexes[a] != complexes[n]

    # Test contrastive loss forward
    h_a = torch.randn(len(anchors), 32)
    h_p = torch.randn(len(anchors), 32)
    h_n = torch.randn(len(anchors), 32)

    loss_fn = CrossComplexContrastiveLoss(margin=0.3)
    loss = loss_fn(h_a, h_p, h_n)
    assert loss.item() >= 0.0


def test_distributionally_robust_loss():
    """Test DRO loss calculation across complexes."""
    sample_losses = torch.tensor([1.0, 2.0, 5.0, 0.5])
    cpx_ids = torch.tensor([0, 0, 1, 1])

    dro_fn = DistributionallyRobustLoss(lambda_dro=0.5, mode="max_penalty")
    loss = dro_fn(sample_losses, cpx_ids)

    # Complex 0 mean: 1.5, Complex 1 mean: 2.75
    # Overall mean: 2.125, Max: 2.75, DRO: 2.125 + 0.5 * 2.75 = 3.50
    assert torch.isclose(loss, torch.tensor(3.50), atol=1e-3)


def test_invariance_probes():
    """Test ComplexIDProbe and ResidualProbe."""
    rng = np.random.RandomState(42)
    H = rng.randn(100, 32)
    cpx = np.array([f"PDB_{i % 5}" for i in range(100)])
    residuals = rng.randn(100)

    cpx_probe = ComplexIDProbe()
    res_cpx = cpx_probe.fit_evaluate(H, cpx)
    assert "probe_accuracy" in res_cpx
    assert 0.0 <= res_cpx["probe_accuracy"] <= 1.0

    res_probe = ResidualProbe()
    res_res = res_probe.fit_evaluate(H, residuals)
    assert "residual_probe_r2" in res_res
    assert "residual_probe_corr" in res_res


def test_orthogonality_and_preservation_metrics():
    """Test orthogonality and mutation preservation metrics."""
    rng = np.random.RandomState(42)
    H = rng.randn(100, 16)
    pw = rng.randn(100)
    residuals = rng.randn(100)
    mut_keys = np.array([f"MUT_{i % 10}" for i in range(100)])
    cpx = np.array([f"PDB_{i % 20}" for i in range(100)])

    ortho = compute_orthogonality_metrics(H, pw, residuals)
    assert "corr_pc1_pairwise" in ortho
    assert "mean_abs_corr_residual" in ortho

    pres = compute_mutation_preservation(H, mut_keys, cpx)
    assert "mean_same_mutation_cross_cpx_sim" in pres
    assert "preservation_margin" in pres


def test_negative_controls():
    """Test negative control transformations."""
    cpx = np.array(["A", "B", "C", "D", "E"])
    res = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

    cpx_shuff = generate_shuffled_complex_labels(cpx, seed=42)
    assert len(cpx_shuff) == len(cpx)

    res_shuff = generate_shuffled_residuals(res, seed=42)
    assert len(res_shuff) == len(res)

    emb = generate_random_embedding(50, latent_dim=32, seed=42)
    assert emb.shape == (50, 32)

    cpx_emb = generate_complex_id_only_embedding(cpx, latent_dim=32, seed=42)
    assert cpx_emb.shape == (5, 32)


def test_safety_gate_logic():
    """Test Stage25SafetyGate promotion logic."""
    gate = Stage25SafetyGate(champ_r2=0.257009, champ_sse=1072.8873, sst=1444.0118)
    rng = np.random.RandomState(42)
    y_true = rng.randn(976)
    y_champ = y_true + rng.normal(0, 1.0, 976)
    
    # Inferior candidate
    y_bad = y_true + rng.normal(0, 1.5, 976)
    eval_bad = gate.evaluate(y_true, y_bad, y_champ)
    assert eval_bad["is_promoted"] is False
    assert eval_bad["verdict"] == "KEEP STAGE21 CHAMPION"
    assert np.allclose(eval_bad["delivery"]["predictions"], y_champ)


def test_bootstrap_and_permutation():
    """Test statistical test functions."""
    rng = np.random.RandomState(42)
    y_true = rng.randn(100)
    y_cand = y_true + rng.normal(0, 0.8, 100)
    y_ref = y_true + rng.normal(0, 0.9, 100)

    boot = run_paired_bootstrap(y_true, y_cand, y_ref, n_boot=200, seed=42, sst=100.0)
    assert "ci95_delta_r2" in boot
    assert "p_value_two_sided" in boot

    perm = run_permutation_test(y_true, y_cand, y_ref, n_perm=500, seed=42)
    assert "permutation_p_value" in perm


def test_deterministic_reproducibility():
    """Verify deterministic behavior across repeated executions."""
    emb1 = generate_random_embedding(100, 32, seed=99)
    emb2 = generate_random_embedding(100, 32, seed=99)
    assert np.allclose(emb1, emb2)
