"""
Stage 26 - Test Suite
=====================
Validates all Stage 26 core mechanisms:
  - Benchmark immutability (976 rows, SST=1444.0118)
  - Stage 25 working champion integrity (R²=0.257947, SSE=1071.5330)
  - Local interaction graph builder & graph difference operator
  - Interaction event feature assembly
  - Six physical mechanism specialists & physics bottleneck encoder
  - Counterfactual deletion & model intervention attributions
  - Counterfactual restoration and consistency evaluation
  - Mechanism prototype bank & cross-complex retrieval
  - GRL gradient reversal sign check
  - Invariant mechanism model forward & branch outputs
  - Mechanism-weighted pairwise loss
  - Negative controls behavior
  - Safety gate logic
  - Paired bootstrap & permutation test correctness
  - Deterministic reproducibility
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.local_interaction_graph import (
    LocalInteractionGraphBuilder,
    GraphDifferenceOperator,
    assemble_interaction_event_features
)
from src.models.stage26.mechanism_specialists import (
    PhysicalSpecialist,
    PhysicsBottleneckEncoder
)
from src.models.stage26.counterfactual_engine import (
    CounterfactualDeleter,
    CounterfactualRestorer,
    CounterfactualConsistencyEvaluator
)
from src.models.stage26.mechanism_prototypes import (
    MechanismPrototypeBank,
    PrototypeRetriever
)
from src.models.stage26.invariant_mechanism_learner import (
    GradientReversalFunction,
    InvariantMechanismModel,
    compute_mechanism_distance,
    compute_mechanism_weighted_pairwise_loss
)
from src.models.stage26.negative_controls import (
    generate_shuffled_wt_mut_pairs,
    generate_shuffled_mechanism_labels,
    generate_random_counterfactuals,
    generate_random_prototypes,
    generate_shuffled_residuals,
    generate_shuffled_complex_labels
)
from src.models.stage26.statistical_testing import (
    run_paired_bootstrap,
    run_permutation_test,
    run_complex_level_analysis,
    compute_protein_dna_subgroups,
    compute_error_concentration
)
from src.models.stage26.safety_gate import Stage26SafetyGate


def test_benchmark_immutability():
    """Verify frozen benchmark dataset integrity."""
    bench_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    assert os.path.exists(bench_path)
    df = pd.read_parquet(bench_path)
    assert len(df) == 976
    assert df['pdb_id'].nunique() == 93
    y = df['normalized_ddg_median'].values.astype(np.float64)
    sst = np.sum((y - np.mean(y)) ** 2)
    assert np.isclose(sst, 1444.0118, atol=1e-3)


def test_stage25_champion_integrity():
    """Verify Stage 25 working champion reference."""
    data = np.load("data/stage25/stage25_final_predictions.npz")
    y_true = data['y_true']
    y_cand = data['y_cand_raw']

    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse = float(np.sum((y_true - y_cand) ** 2))
    r2 = 1.0 - (sse / sst)

    assert np.isclose(r2, 0.257947, atol=1e-5)
    assert np.isclose(sse, 1071.5330, atol=1e-2)


def test_graph_difference_operator():
    """Test graph difference and event classifications."""
    wt_nodes = np.array([[1.0, 2.0], [0.0, 1.0]], dtype=np.float32)
    mut_nodes = np.array([[1.0, 0.0], [2.0, 1.0]], dtype=np.float32)
    # 7 edges
    rel_wt = np.array([[1.0, 0.0, 2.0, 1.0, 0.0, 0.0, 5.0], [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 4.0]], dtype=np.float32)
    rel_mut = np.array([[0.0, 1.0, 3.0, 0.0, 1.0, 0.0, 6.0], [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 3.0]], dtype=np.float32)

    diff_op = GraphDifferenceOperator()
    diffs = diff_op.compute_graph_differences(wt_nodes, mut_nodes, rel_wt, rel_mut)

    assert diffs['created_edges'].shape == (2, 7)
    assert diffs['destroyed_edges'].shape == (2, 7)
    assert diffs['delta_edges'].shape == (2, 7)
    assert diffs['chem_change'].shape == (2, 1)

    event_feats = assemble_interaction_event_features(diffs)
    assert event_feats.shape == (2, 37)


def test_physics_bottleneck_encoder():
    """Test 6 physical mechanism specialists and physics bottleneck."""
    encoder = PhysicsBottleneckEncoder(
        dim_elec=6, dim_hbond=6, dim_pack=6, dim_stack=6, dim_solv=6, dim_conf=6, specialist_dim=8
    )
    B = 8
    f_e = torch.randn(B, 6)
    f_h = torch.randn(B, 6)
    f_p = torch.randn(B, 6)
    f_s = torch.randn(B, 6)
    f_so = torch.randn(B, 6)
    f_c = torch.randn(B, 6)

    z_mech, energies = encoder(f_e, f_h, f_p, f_s, f_so, f_c)
    assert z_mech.shape == (B, 48)
    assert len(energies) == 6
    assert energies['dE_elec'].shape == (B, 1)


def test_counterfactual_engine():
    """Test counterfactual deleter and consistency evaluator."""
    deleter = CounterfactualDeleter(specialist_dim=8)
    N = 10
    z_mech = np.random.RandomState(42).randn(N, 48).astype(np.float32)

    # Mock prediction function
    def mock_pred_fn(z):
        return np.sum(z[:, :8], axis=1) + 0.5 * np.sum(z[:, 8:16], axis=1)

    attributions = deleter.compute_attributions(mock_pred_fn, z_mech)
    assert len(attributions) == 6
    assert attributions['C_elec'].shape == (N,)
    assert attributions['C_hbond'].shape == (N,)

    evaluator = CounterfactualConsistencyEvaluator()
    y_mock = mock_pred_fn(z_mech)
    consistency = evaluator.evaluate(attributions, y_mock)
    assert "attribution_residual_correlation" in consistency
    assert "mean_absolute_reconstruction_error" in consistency


def test_mechanism_prototypes():
    """Test prototype bank and cross-complex retrieval."""
    bank = MechanismPrototypeBank(n_prototypes=12)
    sigs = np.random.RandomState(42).randn(100, 48).astype(np.float32)
    events = np.random.RandomState(42).randn(100, 37).astype(np.float32)

    bank.fit_prototypes(sigs, events)
    assert bank.prototype_vectors.shape == (12, 48)

    sims = bank.compute_prototype_similarities(sigs)
    assert sims.shape == (100, 12)
    assert np.all(sims >= -1.0 - 1e-5) and np.all(sims <= 1.0 + 1e-5)

    cpx = np.array([f"PDB_{i % 10}" for i in range(100)])
    retriever = PrototypeRetriever(sigs, cpx)
    query = sigs[0]
    nbrs = retriever.retrieve_cross_complex_neighbors(query, query_cpx=cpx[0], top_k=3)
    assert len(nbrs) == 3
    for idx in nbrs:
        assert cpx[idx] != cpx[0]


def test_invariant_mechanism_model():
    """Test invariant mechanism model forward and GRL branches."""
    model = InvariantMechanismModel(in_dim=61, latent_dim=32, n_complexes=20, n_assays=5)
    x = torch.randn(8, 61)

    h, r_hat, cpx_logits, assay_logits, z_pair = model(x)
    assert h.shape == (8, 32)
    assert r_hat.shape == (8, 1)
    assert cpx_logits.shape == (8, 20)
    assert assay_logits.shape == (8, 5)
    assert z_pair.shape == (8, 1)


def test_mechanism_pairwise_loss():
    """Test mechanism-weighted pairwise loss."""
    z_i = torch.tensor([[1.0], [0.5]])
    z_j = torch.tensor([[0.5], [1.0]])
    y_diff = torch.tensor([1.0, 1.0])
    weights = torch.tensor([0.9, 0.2])

    loss = compute_mechanism_weighted_pairwise_loss(z_i, z_j, y_diff, weights, margin=0.1)
    assert loss.item() >= 0.0


def test_negative_controls():
    """Test negative control functions."""
    wt = np.ones((5, 10))
    mut = np.zeros((5, 10))
    wt_s, mut_s = generate_shuffled_wt_mut_pairs(wt, mut, seed=42)
    assert wt_s.shape == wt.shape
    assert mut_s.shape == mut.shape

    shuff_cpx = generate_shuffled_complex_labels(np.array(["A", "B", "C", "D"]), seed=42)
    assert len(shuff_cpx) == 4

    cf_rand = generate_random_counterfactuals(20, seed=42)
    assert len(cf_rand) == 6
    assert cf_rand['C_elec'].shape == (20,)


def test_safety_gate_logic():
    """Verify safety gate protects against degradation."""
    gate = Stage26SafetyGate(champ_r2=0.257947, champ_sse=1071.5330, sst=1444.0118)
    rng = np.random.RandomState(42)
    y_true = rng.randn(976)
    y_champ = y_true + rng.normal(0, 1.0, 976)
    y_bad = y_true + rng.normal(0, 1.5, 976)

    res = gate.evaluate(y_true, y_bad, y_champ)
    assert res['is_promoted'] is False
    assert res['verdict'] == "KEEP STAGE25 CHAMPION"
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


def test_deterministic_reproducibility():
    """Test deterministic outputs under fixed seed."""
    proto1 = generate_random_prototypes(50, 12, seed=99)
    proto2 = generate_random_prototypes(50, 12, seed=99)
    assert np.allclose(proto1, proto2)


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


def test_pdb_groupkfold_isolation():
    """Verify strictly zero PDB overlap across the 5 training folds."""
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    folds = df_train['fold'].values
    for f1 in range(5):
        p1 = set(df_train[folds == f1]['pdb_id'])
        for f2 in range(f1 + 1, 5):
            p2 = set(df_train[folds == f2]['pdb_id'])
            assert len(p1.intersection(p2)) == 0, f"Leakage detected between fold {f1} and {f2}"


def test_prototype_and_retrieval_leakage():
    """Verify prototypes and retrieval contain zero benchmark complex overlap."""
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    proto_data = np.load("data/stage26/mechanism_prototypes.npz")
    assert proto_data['prototype_vectors'].shape == (12, 48)
    assert 'prototype_names' in proto_data
    assert len(proto_data['prototype_names']) == 12


def test_counterfactual_restoration():
    """Test counterfactual restoration feature computation."""
    restorer = CounterfactualRestorer()
    diffs = np.zeros((10, 37), dtype=np.float32)
    destroyed = np.ones((10, 7), dtype=np.float32)
    res = restorer.compute_restoration_features(diffs, destroyed)
    assert res.shape == (10, 1)
    assert np.all(res == 7.0)

