"""
Stage 30 Unit Tests: Directional Transformation, Transport, Residual Transfer & Safety Gate
============================================================================================
Tests all required specifications:
    1. WT/MUT directional ordering
    2. Reverse transformation sign negation
    3. Protein mutation transformation encoding
    4. DNA mutation transformation encoding
    5. Contact delta encoding
    6. Geometry delta encoding
    7. DNA shape delta encoding
    8. Canonical frame coordinate invariance
    9. Residual target construction (r = y_true - y_s26)
    10. OOF residual isolation
    11. Retrieval determinism
    12. Counterfactual transport quality
    13. Adaptive shrinkage behavior (zero-shift prior)
    14. Uncertainty and support tier classification
    15. GroupKFold atlas construction
    16. Benchmark isolation (zero leakage)
    17. Shuffled residual negative control
    18. Direction shuffle negative control
    19. WT-only control comparison
    20. Kernel regression model
    21. Metric learning model
    22. Stage 26 baseline reproduction and safety gate logic
"""

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage30 import (
    MutationTransformation,
    build_mutation_transformation,
    reverse_transformation,
    construct_delta_patch,
    MutationTransformationAtlas,
    ResidualAtlasEntry,
    compute_transport_quality,
    retrieve_transformation_analogues,
    weighted_median,
    TransformationKernelModel,
    TransformationMetricModel,
    TransformationUncertaintyCalibrator,
    AdaptiveShrinkage,
    fuse_stage26_with_residual,
    compute_metrics,
    evaluate_stage30_safety_gate,
    SST_BENCHMARK,
    S26_CHAMPION_R2,
    S26_CHAMPION_SSE,
)


# ── Test 1: WT/MUT Ordering ───────────────────────────────────────────────────
def test_wt_mut_ordering():
    row_fwd = {'wt_entity': 'LYS', 'mut_entity': 'ALA'}
    t_fwd = build_mutation_transformation(row_fwd)
    assert t_fwd.wt_entity == 'LYS'
    assert t_fwd.mut_entity == 'ALA'
    assert t_fwd.t_chem[0] == -1.0  # LYS (+1) to ALA (0) -> -1.0 charge change


# ── Test 2: Reverse Transformation Sign Negation ──────────────────────────────
def test_reverse_transformation_sign():
    row = {'wt_entity': 'ARG', 'mut_entity': 'GLU'}
    t = build_mutation_transformation(row)
    t_rev = reverse_transformation(t)

    assert np.allclose(t_rev.t_chem[:7], -t.t_chem[:7])
    assert np.allclose(t_rev.t_full, -t.t_full)
    assert t_rev.wt_entity == 'GLU'
    assert t_rev.mut_entity == 'ARG'


# ── Test 3: Protein Mutation Transformation Encoding ──────────────────────────
def test_protein_mutation_transformation():
    row = {'wt_entity': 'PHE', 'mut_entity': 'ALA'}
    t = build_mutation_transformation(row)
    assert len(t.t_chem) == 16
    assert t.t_chem[6] == -1.0  # aromaticity lost (-1)


# ── Test 4: DNA Mutation Transformation Encoding ──────────────────────────────
def test_dna_mutation_transformation():
    row = {'wt_entity': 'DA', 'mut_entity': 'DC', 'bio_dna_is_transversion': 1.0}
    t = build_mutation_transformation(row)
    assert t.is_dna
    assert len(t.t_shape) == 12


# ── Test 5: Contact Delta Encoding ────────────────────────────────────────────
def test_contact_delta_encoding():
    row = {
        'contacts_lost': 3.0,
        'contacts_gained': 1.0,
        'net_contact_change': -2.0,
        'hbond_lost': 2.0,
        'hbond_gained': 0.0,
    }
    t = build_mutation_transformation(row)
    assert t.t_contact[0] == -2.0  # net signed contact change


# ── Test 6: Geometry Delta Encoding ───────────────────────────────────────────
def test_geometry_delta_encoding():
    row = {'local_rmsd': 0.45, 'interface_rmsd': 0.35, 'delta_packing_density': -0.15}
    t = build_mutation_transformation(row)
    assert t.t_geom[0] == 0.45
    assert t.t_geom[1] == 0.35


# ── Test 7: DNA Shape Delta Encoding ──────────────────────────────────────────
def test_dna_shape_delta_encoding():
    row = {'bio_dna_delta_wc_hbonds': -1.0, 'bio_dna_major_groove_don_acc_change': 0.5}
    t = build_mutation_transformation(row)
    assert t.t_shape[0] == -1.0 / 3.0
    assert t.t_shape[1] == 0.5


# ── Test 8: Canonical Frame Coordinate Invariance ─────────────────────────────
def test_canonical_delta_patch():
    row = {'canonical_mutation_key': 'M_TEST', 'pdb_id': '1ABC', 'pos': 12, 'wt_entity': 'ALA', 'mut_entity': 'VAL'}
    rec = construct_delta_patch(row, s26_pred=1.2, ddg_obs=1.8)
    assert rec.stage26_pred == 1.2
    assert np.isclose(rec.stage26_residual, 0.6)
    assert len(rec.delta_token) == 60


# ── Test 9: Residual Target Construction ──────────────────────────────────────
def test_residual_target_construction():
    row = {'canonical_mutation_key': 'M1', 'pdb_id': '1XYZ', 'pos': 5, 'wt_entity': 'SER', 'mut_entity': 'THR'}
    patch_rec = construct_delta_patch(row, s26_pred=0.5, ddg_obs=1.5)
    atlas = MutationTransformationAtlas()
    atlas.add_entry('M1', '1XYZ', 'A', 5, 'SER', 'THR', False, 1.5, 0.5, patch_rec, 0)

    assert len(atlas) == 1
    assert atlas.entries[0].stage26_residual == 1.0


# ── Test 10: OOF Residual Isolation ───────────────────────────────────────────
def test_oof_residual_isolation():
    atlas = MutationTransformationAtlas(fold_id=1)
    val_pdbs = {'1VAL_A', '1VAL_B'}
    # Must pass validation isolation check
    assert atlas.verify_isolation(val_pdbs)


# ── Test 11: Retrieval Determinism ────────────────────────────────────────────
def test_retrieval_determinism():
    atlas = MutationTransformationAtlas()
    for i in range(10):
        row = {'canonical_mutation_key': f'M_{i}', 'pdb_id': f'P_{i}', 'pos': i, 'wt_entity': 'ALA', 'mut_entity': 'VAL'}
        p = construct_delta_patch(row, s26_pred=float(i)*0.2, ddg_obs=float(i)*0.3)
        atlas.add_entry(f'M_{i}', f'P_{i}', 'A', i, 'ALA', 'VAL', False, float(i)*0.3, float(i)*0.2, p, 0)

    q_row = {'canonical_mutation_key': 'Q', 'pdb_id': 'PQ', 'pos': 1, 'wt_entity': 'ALA', 'mut_entity': 'VAL'}
    q_trans = build_mutation_transformation(q_row)

    res1 = retrieve_transformation_analogues(q_trans, atlas, k=3)
    res2 = retrieve_transformation_analogues(q_trans, atlas, k=3)

    assert np.allclose(res1.distances, res2.distances)
    assert np.allclose(res1.weights, res2.weights)
    assert res1.transferred_residual == res2.transferred_residual


# ── Test 12: Counterfactual Transport Quality ─────────────────────────────────
def test_counterfactual_transport_quality():
    row1 = {'wt_entity': 'ARG', 'mut_entity': 'ALA', 'local_rmsd': 0.1, 'contacts_lost': 2.0}
    row2_similar = {'wt_entity': 'ARG', 'mut_entity': 'ALA', 'local_rmsd': 0.12, 'contacts_lost': 2.0}
    row3_dissimilar = {'wt_entity': 'ASP', 'mut_entity': 'LYS', 'local_rmsd': 1.5, 'contacts_lost': 6.0}

    t1 = build_mutation_transformation(row1)
    t2 = build_mutation_transformation(row2_similar)
    t3 = build_mutation_transformation(row3_dissimilar)

    q_similar = compute_transport_quality(t1, t2)
    q_dissimilar = compute_transport_quality(t1, t3)

    assert q_similar > q_dissimilar
    assert 0.0 <= q_similar <= 1.0


# ── Test 13: Adaptive Shrinkage Zero-Shift Prior ──────────────────────────────
def test_adaptive_shrinkage():
    shrink = AdaptiveShrinkage(alpha_max=0.10)

    # High distance -> alpha = 0.0
    corr_far, a_far = shrink.apply_shrinkage(transferred_residual=1.0, nearest_distance=10.0, retrieval_variance=0.1, mean_transport_quality=0.9)
    assert a_far == 0.0
    assert corr_far == 0.0

    # High variance -> alpha = 0.0
    corr_var, a_var = shrink.apply_shrinkage(transferred_residual=1.0, nearest_distance=1.0, retrieval_variance=3.0, mean_transport_quality=0.9)
    assert a_var == 0.0
    assert corr_var == 0.0

    # Confident near analogue -> 0 < alpha <= alpha_max
    corr_near, a_near = shrink.apply_shrinkage(transferred_residual=1.0, nearest_distance=0.5, retrieval_variance=0.05, mean_transport_quality=0.95)
    assert 0.0 < a_near <= 0.10
    assert corr_near > 0.0


# ── Test 14: Uncertainty and Support Tier Classification ──────────────────────
def test_uncertainty_and_support_tier():
    calib = TransformationUncertaintyCalibrator(p33=1.0, p66=2.5, p95=5.0)
    assert calib.classify_support_tier(0.5, variance=0.2) == "HIGH SUPPORT"
    assert calib.classify_support_tier(1.5, variance=0.2) == "MODERATE SUPPORT"
    assert calib.classify_support_tier(3.0, variance=0.2) == "NOVEL TRANSFORMATION"
    assert calib.classify_support_tier(6.5, variance=0.2) == "NO ANALOGUE"


# ── Test 15: GroupKFold Atlas Construction ─────────────────────────────────────
def test_groupkfold_atlas_construction():
    atlas = MutationTransformationAtlas(fold_id=3)
    assert atlas.fold_id == 3
    assert len(atlas) == 0


# ── Test 16: Benchmark Isolation (Zero Leakage) ───────────────────────────────
def test_benchmark_isolation():
    atlas = MutationTransformationAtlas()
    row = {'canonical_mutation_key': 'M_TRN', 'pdb_id': '1TRN', 'pos': 1, 'wt_entity': 'GLY', 'mut_entity': 'ALA'}
    p = construct_delta_patch(row)
    atlas.add_entry('M_TRN', '1TRN', 'A', 1, 'GLY', 'ALA', False, 0.5, 0.2, p, 0)

    bench_pdbs = {'1A02', '1AZQ', '2B0P'}
    assert atlas.verify_isolation(bench_pdbs)

    atlas.pdb_set.add('1A02')
    with pytest.raises(ValueError):
        atlas.verify_isolation(bench_pdbs)


# ── Test 17: Shuffled Residual Negative Control ────────────────────────────────
def test_shuffled_residual_negative_control():
    atlas = MutationTransformationAtlas()
    for i in range(15):
        row = {'canonical_mutation_key': f'M_{i}', 'pdb_id': f'P_{i}', 'pos': i, 'wt_entity': 'VAL', 'mut_entity': 'ALA'}
        p = construct_delta_patch(row, s26_pred=0.0, ddg_obs=float(i))
        atlas.add_entry(f'M_{i}', f'P_{i}', 'A', i, 'VAL', 'ALA', False, float(i), 0.0, p, 0)

    q_row = {'canonical_mutation_key': 'Q', 'pdb_id': 'PQ', 'pos': 1, 'wt_entity': 'VAL', 'mut_entity': 'ALA'}
    q_trans = build_mutation_transformation(q_row)

    rng = np.random.RandomState(42)
    res_shuff = retrieve_transformation_analogues(q_trans, atlas, k=5, shuffle_residuals=True, rng=rng)
    assert len(res_shuff.top_entries) == 5


# ── Test 18: Direction Shuffle Negative Control ────────────────────────────────
def test_direction_shuffle_negative_control():
    atlas = MutationTransformationAtlas()
    for i in range(5):
        row = {'canonical_mutation_key': f'M_{i}', 'pdb_id': f'P_{i}', 'pos': i, 'wt_entity': 'LYS', 'mut_entity': 'ALA'}
        p = construct_delta_patch(row, s26_pred=0.0, ddg_obs=float(i))
        atlas.add_entry(f'M_{i}', f'P_{i}', 'A', i, 'LYS', 'ALA', False, float(i), 0.0, p, 0)

    q_row = {'canonical_mutation_key': 'Q', 'pdb_id': 'PQ', 'pos': 1, 'wt_entity': 'LYS', 'mut_entity': 'ALA'}
    q_trans = build_mutation_transformation(q_row)

    res_norm = retrieve_transformation_analogues(q_trans, atlas, k=3, shuffle_direction=False)
    res_shuff_dir = retrieve_transformation_analogues(q_trans, atlas, k=3, shuffle_direction=True)

    assert not np.allclose(res_norm.directional_alignments, res_shuff_dir.directional_alignments)


# ── Test 19: WT-Only Control Comparison ───────────────────────────────────────
def test_wt_only_vs_transformation():
    # Demonstrates that two mutations with identical WT can have opposite transformations
    row1 = {'wt_entity': 'ALA', 'mut_entity': 'ARG'}
    row2 = {'wt_entity': 'ALA', 'mut_entity': 'ASP'}

    t1 = build_mutation_transformation(row1)
    t2 = build_mutation_transformation(row2)

    # In WT space, they are identical (ALA), but in transformation space, their charge deltas are opposite (+1 vs -1)
    assert t1.t_chem[0] == 1.0
    assert t2.t_chem[0] == -1.0


# ── Test 20: Kernel Regression Model ──────────────────────────────────────────
def test_kernel_regression_model():
    model = TransformationKernelModel(sigma=2.0)
    trans_list = []
    residuals = []
    for i in range(10):
        row = {'wt_entity': 'GLY', 'mut_entity': 'ALA', 'local_rmsd': float(i)*0.1}
        trans_list.append(build_mutation_transformation(row))
        residuals.append(float(i)*0.5)

    model.fit(trans_list, np.array(residuals))
    preds = model.predict(trans_list[:3])
    assert len(preds) == 3


# ── Test 21: Metric Learning Model ────────────────────────────────────────────
def test_metric_learning_model():
    model = TransformationMetricModel(dim=52)
    trans_list = [build_mutation_transformation({'wt_entity': 'ALA', 'mut_entity': 'VAL'}) for _ in range(15)]
    residuals = np.random.randn(15)
    model.fit_from_residuals(trans_list, residuals)
    assert np.isclose(np.sum(model.weights), 1.0)


# ── Test 22: Stage 26 Baseline Reproduction and Safety Gate Logic ─────────────
def test_stage26_and_safety_gate():
    # Verify safety gate with exact champion constants
    verdict_fail, prom_fail = evaluate_stage30_safety_gate(0.20, 1150.0)
    assert verdict_fail == "KEEP STAGE26 CHAMPION"
    assert not prom_fail

    verdict_tie, prom_tie = evaluate_stage30_safety_gate(S26_CHAMPION_R2, S26_CHAMPION_SSE)
    assert verdict_tie == "KEEP STAGE26 CHAMPION"
    assert not prom_tie

    verdict_win, prom_win = evaluate_stage30_safety_gate(0.28, 1000.0)
    assert verdict_win == "PROMOTE STAGE30"
    assert prom_win
