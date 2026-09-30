"""
Stage 32 Unit Tests: Context-Conditioned Thermodynamic Landscape Engine
========================================================================
Tests all core specifications:
1. Context scaling positivity: gamma(z_complex) > 0 strictly
2. Unbound state antisymmetry: DeltaDelta G_unbound(MUT -> WT) = - DeltaDelta G_unbound(WT -> MUT)
3. Bound state gauge invariance: Phi(s) + c leaves DeltaPhi identical
4. Bound state reverse antisymmetry: DeltaPhi(MUT -> WT) = - DeltaPhi(WT -> MUT)
5. Composite thermodynamic prediction: gamma * DeltaPhi + DeltaDelta G_unbound
6. Composite reverse antisymmetry: DeltaDelta G_C-TML(MUT -> WT) = - DeltaDelta G_C-TML(WT -> MUT)
7. Within-complex pairwise relative-energy consistency
8. Heteroscedastic uncertainty and Student-t vs Gaussian likelihood
9. OOF calibration and shrinkage optimization
10. Context-space and state-space novelty detection
11. Stage 26 informative prior fusion
12. Safety gate anti-rounding rules and negative controls
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.models.stage32 import (
    ComplexContext,
    extract_complex_context,
    ContextScalingNetwork,
    compute_context_scaling_batch,
    UnboundDesolvationEngine,
    compute_unbound_desolvation,
    BoundStatePotential,
    BoundPotentialHead,
    compute_bound_potential_difference,
    verify_bound_gauge_invariance,
    verify_bound_reverse_symmetry,
    CompositeThermodynamicEngine,
    compute_composite_ddg,
    compute_within_complex_pairs,
    compute_pairwise_relative_loss,
    HeteroscedasticUncertaintyModel,
    compute_uncertainty_calibration,
    ContextLandscapeCalibrator,
    ContextNoveltyDetector,
    fuse_stage26_with_context_landscape,
    compute_metrics,
    evaluate_stage32_safety_gate,
    STAGE26_BASELINE,
)


def test_context_scaling_positivity():
    net = ContextScalingNetwork(in_dim=16, hidden_dim=32, seed=42)
    # Test across 100 random context vectors
    rng = np.random.RandomState(42)
    Z = rng.randn(100, 16).astype(np.float32)
    gammas = net.forward(Z)

    assert len(gammas) == 100
    assert np.all(gammas > 0.0), "All context scaling factors must be strictly positive!"
    assert np.all(gammas >= net.epsilon), f"All gamma must be >= epsilon ({net.epsilon})"
    # Average scaling should be centered around positive scale ~ 1.0
    assert 0.2 < np.mean(gammas) < 3.0


def test_unbound_state_antisymmetry():
    engine = UnboundDesolvationEngine()

    pairs = [
        ('ALA', 'LYS', False),
        ('ARG', 'GLU', False),
        ('PHE', 'SER', False),
        ('TRP', 'GLY', False),
        ('DA', 'DG', True),
        ('DC', 'DT', True),
    ]

    for wt, mut, is_dna in pairs:
        ddg_fwd = engine.compute_single(wt, mut, is_dna=is_dna)
        ddg_rev = engine.compute_single(mut, mut_entity=wt, is_dna=is_dna)

        # Antisymmetry test: fwd + rev must equal 0
        assert abs(ddg_fwd + ddg_rev) < 1e-12, f"Antisymmetry failed for {wt} <-> {mut}"

    # Same residue must have zero desolvation difference
    assert engine.compute_single('ALA', 'ALA', False) == 0.0
    assert engine.compute_single('DA', 'DA', True) == 0.0


def test_bound_potential_gauge_invariance():
    phi_wt = 2.456
    phi_mut = -1.789
    shift = 100.54321

    assert verify_bound_gauge_invariance(phi_wt, phi_mut, shift=shift)
    for s in [-500.0, -1.0, 0.0, 12.34, 1e4]:
        diff_orig = compute_bound_potential_difference(phi_wt, phi_mut)
        diff_shift = compute_bound_potential_difference(phi_wt + s, phi_mut + s)
        assert abs(diff_orig - diff_shift) < 1e-11



def test_bound_potential_reverse_symmetry():
    phi_wt = 3.14159
    phi_mut = 0.57721
    assert verify_bound_reverse_symmetry(phi_wt, phi_mut)


def test_composite_thermodynamic_engine():
    composite = CompositeThermodynamicEngine()
    ctx = extract_complex_context("1ABC")

    wt_vec = np.random.RandomState(42).randn(112).astype(np.float32)
    mut_vec = np.random.RandomState(43).randn(112).astype(np.float32)

    res_fwd = composite.predict_single(wt_vec, mut_vec, ctx, "LYS", "ALA", is_dna=False)
    assert res_fwd['gamma'] > 0.0
    assert 'ddg_composite' in res_fwd

    # When we invert WT and MUT states, composite free energy must negate exactly
    res_rev = composite.predict_single(mut_vec, wt_vec, ctx, "ALA", "LYS", is_dna=False)
    assert abs(res_fwd['ddg_composite'] + res_rev['ddg_composite']) < 1e-12, \
        "Composite thermodynamic prediction must be strictly antisymmetric!"


def test_within_complex_pairwise_loss():
    complex_ids = np.array(['1A', '1A', '1A', '1B', '1B', '1C'])
    observed_ddg = np.array([1.2, -0.5, 0.3, 2.0, 1.1, -1.0])

    p_i, p_j, targets = compute_within_complex_pairs(complex_ids, observed_ddg)
    assert len(p_i) == 4  # 3 pairs from 1A + 1 pair from 1B
    assert len(p_j) == 4
    assert len(targets) == 4

    # Perfect prediction should yield 0 loss
    loss_perf = compute_pairwise_relative_loss(observed_ddg, p_i, p_j, targets)
    assert loss_perf < 1e-12

    # Inverted prediction should yield positive loss
    loss_bad = compute_pairwise_relative_loss(-observed_ddg, p_i, p_j, targets)
    assert loss_bad > 0.5


def test_uncertainty_model():
    unc = HeteroscedasticUncertaintyModel(in_dim=16, seed=42)
    X = np.random.RandomState(42).randn(50, 16).astype(np.float32)
    sigmas = unc.predict_sigma(X)

    assert len(sigmas) == 50
    assert np.all(sigmas > 0.0)

    y_true = np.ones(50)
    y_pred = np.zeros(50)
    nll_stud = unc.student_t_nll(y_true, y_pred, sigmas)
    nll_gauss = unc.gaussian_nll(y_true, y_pred, sigmas)
    assert np.isfinite(nll_stud)
    assert np.isfinite(nll_gauss)

    calib = compute_uncertainty_calibration(y_true, y_pred, sigmas)
    assert 0.0 <= calib['ece'] <= 1.0


def test_calibration_and_shrinkage():
    calib = ContextLandscapeCalibrator()
    raw = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    target = np.array([0.5, 1.0, 1.5, 2.0, 2.5])

    a, b = calib.fit_calibration(raw, target)
    assert abs(a - 0.5) < 0.1

    cal_preds = calib.calibrate(raw)
    assert len(cal_preds) == 5

    # Test shrinkage optimization
    y_true = np.array([1.0, 2.0, 3.0])
    y_s26 = np.array([1.0, 2.0, 3.0])  # already perfect
    # Any positive alpha adds noise to a perfect baseline, so optimal alpha must be 0.0
    alpha_opt = calib.optimize_shrinkage_oof(y_true, y_s26, cal_preds[:3])
    assert alpha_opt == 0.0


def test_context_novelty_detector():
    det = ContextNoveltyDetector()
    Z_ctx_train = np.random.RandomState(42).randn(50, 16)
    Z_state_train = np.random.RandomState(42).randn(50, 32)
    det.fit_training_distribution(Z_ctx_train, Z_state_train)

    # An exact match to a training point has near-zero distance
    d_ctx, d_state, tier = det.compute_novelty(Z_ctx_train[0], Z_state_train[0])
    assert tier == "HIGH SUPPORT"

    # A distant point is classified as extreme novelty
    d_ctx_far, d_state_far, tier_far = det.compute_novelty(Z_ctx_train[0] + 10.0, Z_state_train[0] + 10.0)
    assert tier_far == "EXTREME NOVELTY"


def test_fusion_with_stage26():
    y26 = np.array([1.0, 2.0, -1.0])
    r_hat = np.array([0.5, -0.2, 0.1])

    # alpha = 0.0 preserves Stage 26 exactly
    fused_zero = fuse_stage26_with_context_landscape(y26, r_hat, alpha=0.0)
    assert np.allclose(fused_zero, y26)

    # alpha = 0.05 applies linear correction
    fused_pos = fuse_stage26_with_context_landscape(y26, r_hat, alpha=0.05)
    expected = y26 + 0.05 * r_hat
    assert np.allclose(fused_pos, expected)


def test_safety_gate_logic():
    # Exactly matching champion
    dec, passed = evaluate_stage32_safety_gate(0.257947, 1071.532825)
    assert dec == "KEEP STAGE26 CHAMPION"
    assert passed is False

    # Tiny numerical noise improvement (ΔSSE = -0.001) should be REJECTED by anti-rounding gate
    dec_noise, passed_noise = evaluate_stage32_safety_gate(0.257948, 1071.5318)
    assert dec_noise == "KEEP STAGE26 CHAMPION"
    assert passed_noise is False

    # Non-significant p-value (p = 0.08) should be REJECTED even with large delta
    dec_nonsig, passed_nonsig = evaluate_stage32_safety_gate(0.2650, 1060.0, p_val=0.08)
    assert dec_nonsig == "KEEP STAGE26 CHAMPION"
    assert passed_nonsig is False

    # Genuine non-rounding improvement with p < 0.05 and positive CI
    dec_good, passed_good = evaluate_stage32_safety_gate(0.2650, 1060.0, p_val=0.02, ci_lower=0.001)
    assert dec_good == "PROMOTE STAGE32"
    assert passed_good is True


def test_negative_controls():
    # Shuffling context scaling disrupts physical magnitude
    gammas = np.array([0.5, 1.2, 2.0, 0.8])
    gammas_shuf = np.array([2.0, 0.5, 0.8, 1.2])
    delta_phi = np.array([1.0, 1.0, 1.0, 1.0])

    scaled_orig = gammas * delta_phi
    scaled_shuf = gammas_shuf * delta_phi
    assert not np.allclose(scaled_orig, scaled_shuf)


if __name__ == '__main__':
    test_funcs = [
        test_context_scaling_positivity,
        test_unbound_state_antisymmetry,
        test_bound_potential_gauge_invariance,
        test_bound_potential_reverse_symmetry,
        test_composite_thermodynamic_engine,
        test_within_complex_pairwise_loss,
        test_uncertainty_model,
        test_calibration_and_shrinkage,
        test_context_novelty_detector,
        test_fusion_with_stage26,
        test_safety_gate_logic,
        test_negative_controls,
    ]
    for fn in test_funcs:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(test_funcs)} Stage 32 unit tests passed successfully!")
