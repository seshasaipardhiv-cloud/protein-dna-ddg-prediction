"""
Stage 33 Unit Tests: Uncertainty-Gated Thermodynamic Landscape (G-TML)
======================================================================
Tests all core specifications:
1. Shared state encoder parameter identity
2. Potential differencing, gauge invariance, and reverse antisymmetry
3. Smooth novelty attenuation gate: G_novelty(d_nov) in [0, 1]
4. Aleatoric uncertainty confidence gate: G_uncertainty(sigma^2) in [0, 1]
5. Hard physical clipping: |clip(DeltaPhi)| <= delta_clip <= 1.25 kcal/mol
6. Physically bounded interface area fraction: f_interface in [0, 1]
7. Bounded dual-gated residual coupling engine
8. Strict reverse mutation antisymmetry of the gated residual
9. Extreme novelty attenuation: r_gated -> 0 on novel scaffolds
10. Out-of-fold calibration and shrinkage optimization
11. Fusion with Stage 26 baseline
12. Safety gate promotion rules and anti-rounding thresholds
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.models.stage33 import (
    MolecularState,
    build_molecular_state,
    SharedStateEncoder,
    StatePotentialHead,
    StatePotentialModel,
    compute_potential_difference,
    verify_gauge_invariance,
    verify_reverse_mutation_symmetry,
    NoveltyAttenuationGate,
    compute_novelty_gate,
    UncertaintyConfidenceGate,
    compute_uncertainty_gate,
    InterfaceAreaFraction,
    extract_interface_fraction,
    DualGatedCouplingEngine,
    compute_gated_residual,
    GatedLandscapeCalibrator,
    fuse_stage26_with_gated_landscape,
    compute_metrics,
    evaluate_stage33_safety_gate,
    STAGE26_BASELINE,
)


def test_shared_state_encoder():
    enc = SharedStateEncoder(in_dim=112, hidden_dim=64, latent_dim=32, seed=42)
    s_wt = build_molecular_state('LYS', '1ABC', is_dna=False, is_mutant=False)
    s_mut = build_molecular_state('ALA', '1ABC', is_dna=False, is_mutant=True)

    z_wt = enc.encode_state(s_wt)
    z_mut = enc.encode_state(s_mut)

    assert len(z_wt) == 32
    assert len(z_mut) == 32
    assert not np.allclose(z_wt, z_mut)
    # Norm check (L2 normalized)
    assert abs(np.linalg.norm(z_wt) - 1.0) < 1e-5
    assert abs(np.linalg.norm(z_mut) - 1.0) < 1e-5


def test_potential_difference_and_gauge():
    head = StatePotentialHead(latent_dim=32, hidden_dim=16, seed=42)
    z_wt = np.random.RandomState(42).randn(32)
    z_mut = np.random.RandomState(43).randn(32)

    phi_wt = head.compute_potential(z_wt)
    phi_mut = head.compute_potential(z_mut)

    diff = compute_potential_difference(phi_wt, phi_mut)
    assert abs(diff - (phi_wt - phi_mut)) < 1e-12

    # Gauge invariance
    assert verify_gauge_invariance(phi_wt, phi_mut, shift=100.5)
    # Reverse antisymmetry
    assert verify_reverse_mutation_symmetry(phi_wt, phi_mut)


def test_novelty_attenuation_gate():
    gate = NoveltyAttenuationGate(tau_nov=2.0, temperature=0.5)

    # In-distribution (d_nov = 0.5 << 2.0) -> high gate value ~ 1.0
    g_familiar = gate.forward(0.5)
    assert 0.8 < g_familiar <= 1.0

    # At threshold (d_nov = tau_nov = 2.0) -> sigmoid(0) = 0.5
    g_thresh = gate.forward(2.0)
    assert abs(g_thresh - 0.5) < 1e-5

    # Out-of-distribution (d_nov = 6.0 >> 2.0) -> gate closes to ~ 0.0
    g_novel = gate.forward(6.0)
    assert 0.0 <= g_novel < 0.01

    # Monotonicity test
    d_vals = np.linspace(0.0, 8.0, 50)
    g_vals = gate.forward(d_vals)
    assert np.all(np.diff(g_vals) <= 0.0), "Novelty gate must be monotonically non-increasing!"


def test_uncertainty_confidence_gate():
    gate = UncertaintyConfidenceGate(beta=1.0)

    # Zero uncertainty -> gate = 1.0
    assert abs(gate.forward(0.0) - 1.0) < 1e-12

    # Increasing uncertainty monotonically decreases gate
    g1 = gate.forward(0.5)
    g2 = gate.forward(2.0)
    g3 = gate.forward(10.0)
    assert 1.0 > g1 > g2 > g3 > 0.0

    # Large variance strongly dampens correction
    assert gate.forward(100.0) < 0.01


def test_hard_physical_clipping():
    engine = DualGatedCouplingEngine(delta_clip=1.25)

    # Within bounds: unmodified
    res_in = engine.compute_single(delta_phi=0.8, d_nov=0.5, sigma_sq=0.2)
    assert abs(res_in['clipped_phi'] - 0.8) < 1e-5

    # Huge positive delta_phi clipped to +1.25
    res_high = engine.compute_single(delta_phi=10.0, d_nov=0.5, sigma_sq=0.2)
    assert abs(res_high['clipped_phi'] - 1.25) < 1e-5

    # Huge negative delta_phi clipped to -1.25
    res_low = engine.compute_single(delta_phi=-15.0, d_nov=0.5, sigma_sq=0.2)
    assert abs(res_low['clipped_phi'] - (-1.25)) < 1e-5


def test_interface_area_fraction_bounded():
    # Canonical extraction
    f1 = extract_interface_fraction("1ABC")
    assert 0.0 <= f1 <= 1.0

    # Meta-driven extraction
    f2 = extract_interface_fraction("1DEF", {'Delta_SASA': 500.0, 'WT_SASA': 1000.0})
    assert abs(f2 - (500.0 / 1500.0)) < 1e-5
    assert 0.0 <= f2 <= 1.0


def test_dual_gated_coupling_engine():
    engine = DualGatedCouplingEngine(
        tau_nov=2.0,
        temp_nov=0.5,
        beta_unc=1.0,
        delta_clip=1.25,
        kappa_interface=0.2,
    )
    res = engine.compute_single(delta_phi=0.5, d_nov=1.0, sigma_sq=0.3, f_interface=0.4)
    assert 'r_gated' in res
    assert 'g_novelty' in res
    assert 'g_uncertainty' in res
    # r_gated is bounded by delta_clip * (1 + kappa) = 1.25 * 1.2 = 1.5
    assert abs(res['r_gated']) <= 1.5


def test_reverse_antisymmetry_of_gated_residual():
    engine = DualGatedCouplingEngine(tau_nov=2.0, temp_nov=0.5, beta_unc=1.0, delta_clip=1.25)
    # Forward mutation
    res_fwd = engine.compute_single(delta_phi=+0.75, d_nov=1.2, sigma_sq=0.4, f_interface=0.3)
    # Reverse mutation has negated delta_phi, same scaffold properties
    res_rev = engine.compute_single(delta_phi=-0.75, d_nov=1.2, sigma_sq=0.4, f_interface=0.3)

    assert abs(res_fwd['r_gated'] + res_rev['r_gated']) < 1e-12, \
        "Gated residual must be strictly antisymmetric under WT <-> MUT reversal!"


def test_extreme_novelty_attenuation():
    engine = DualGatedCouplingEngine(tau_nov=2.0, temp_nov=0.5, beta_unc=1.0, delta_clip=1.25)
    # Extremely novel scaffold (d_nov = 15.0)
    res_novel = engine.compute_single(delta_phi=1.0, d_nov=15.0, sigma_sq=0.2)
    # Gate should attenuate residual to practically zero
    assert abs(res_novel['r_gated']) < 1e-6
    assert abs(res_novel['g_novelty']) < 1e-6


def test_calibration_and_shrinkage():
    calib = GatedLandscapeCalibrator()
    raw = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
    target = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

    a, b = calib.fit_calibration(raw, target)
    assert abs(a - 0.5) < 0.1

    cal_preds = calib.calibrate(raw)
    assert len(cal_preds) == 5

    # Test shrinkage optimization
    y_true = np.array([1.0, 2.0, 3.0])
    y_s26 = np.array([1.0, 2.0, 3.0])  # already perfect
    alpha_opt = calib.optimize_shrinkage_oof(y_true, y_s26, cal_preds[:3])
    assert alpha_opt == 0.0


def test_fusion_with_stage26():
    y26 = np.array([1.0, 2.0, -1.0])
    r_hat = np.array([0.5, -0.2, 0.1])

    # alpha = 0.0 preserves Stage 26 exactly
    fused_zero = fuse_stage26_with_gated_landscape(y26, r_hat, alpha=0.0)
    assert np.allclose(fused_zero, y26)

    # alpha = 0.05 applies linear correction
    fused_pos = fuse_stage26_with_gated_landscape(y26, r_hat, alpha=0.05)
    assert np.allclose(fused_pos, y26 + 0.05 * r_hat)


def test_safety_gate_logic():
    # Exact match to champion
    dec, passed = evaluate_stage33_safety_gate(0.257947, 1071.532825)
    assert dec == "KEEP STAGE26 CHAMPION"
    assert passed is False

    # Tiny noise improvement (< 0.05 SSE delta) rejected
    dec_noise, passed_noise = evaluate_stage33_safety_gate(0.257948, 1071.5318)
    assert dec_noise == "KEEP STAGE26 CHAMPION"
    assert passed_noise is False

    # Non-significant p-value rejected
    dec_p, passed_p = evaluate_stage33_safety_gate(0.2650, 1060.0, p_val=0.08)
    assert dec_p == "KEEP STAGE26 CHAMPION"
    assert passed_p is False

    # Genuine significant improvement promoted
    dec_good, passed_good = evaluate_stage33_safety_gate(0.2650, 1060.0, p_val=0.02, ci_lower=0.001)
    assert dec_good == "PROMOTE STAGE33"
    assert passed_good is True


if __name__ == '__main__':
    test_funcs = [
        test_shared_state_encoder,
        test_potential_difference_and_gauge,
        test_novelty_attenuation_gate,
        test_uncertainty_confidence_gate,
        test_hard_physical_clipping,
        test_interface_area_fraction_bounded,
        test_dual_gated_coupling_engine,
        test_reverse_antisymmetry_of_gated_residual,
        test_extreme_novelty_attenuation,
        test_calibration_and_shrinkage,
        test_fusion_with_stage26,
        test_safety_gate_logic,
    ]
    for fn in test_funcs:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(test_funcs)} Stage 33 unit tests passed successfully!")
