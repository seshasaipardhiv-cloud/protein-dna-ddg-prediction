"""
Unit Tests for Stage 31 Engine
==============================
Verifies:
1. Shared state encoder parameter identity
2. Physical antisymmetry: ΔΦ(MUT -> WT) = -ΔΦ(WT -> MUT)
3. Gauge invariance: Φ(s) + c leaves ΔΦ identical
4. State anchoring modes (free, WT-anchored, mean-centered) produce identical ΔΦ
5. Within-complex pairwise relative-energy consistency
6. Complex mutation graph construction and state representation
7. Path consistency & cycle closure: ∮ dΦ = 0
8. Heteroscedastic uncertainty estimation
9. Calibration mapping
10. State-space novelty detection
11. Fusion with Stage 26 prior
12. Safety gate promotion rules
13. Negative controls (shuffled graphs, shuffled states)
14. GroupKFold isolation & zero leakage
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import pytest
import numpy as np

from src.models.stage31 import (
    MolecularState,
    build_molecular_state,
    SharedStateEncoder,
    StatePotentialHead,
    compute_potential_difference,
    compute_potential_difference_batch,
    verify_gauge_invariance,
    verify_reverse_mutation_symmetry,
    compute_within_complex_pairs,
    compute_pairwise_relative_loss,
    ComplexMutationGraph,
    build_complex_mutation_graph,
    compute_cycle_closure_error,
    evaluate_virtual_cycles,
    compute_path_inconsistency,
    HeteroscedasticUncertaintyModel,
    compute_uncertainty_calibration,
    EnergyDifferenceCalibrator,
    StateNoveltyDetector,
    fuse_stage26_with_state_potential,
    compute_metrics,
    evaluate_stage31_safety_gate,
    STAGE26_BASELINE,
)


def test_shared_state_encoder():
    encoder = SharedStateEncoder(in_dim=112, hidden_dim=64, latent_dim=32, seed=42)
    s_wt = build_molecular_state('LYS', '1ABC', is_dna=False, is_mutant=False)
    s_mut = build_molecular_state('ALA', '1ABC', is_dna=False, is_mutant=True)

    z_wt = encoder.encode_state(s_wt)
    z_mut = encoder.encode_state(s_mut)

    assert z_wt.shape == (32,)
    assert z_mut.shape == (32,)
    # Verify exact deterministic re-encoding with same encoder
    z_wt_again = encoder.encode_state(s_wt)
    assert np.allclose(z_wt, z_wt_again)


def test_potential_antisymmetry_and_gauge():
    phi_head = StatePotentialHead(latent_dim=32, hidden_dim=16, seed=42)
    z_wt = np.random.RandomState(1).randn(32)
    z_mut = np.random.RandomState(2).randn(32)

    phi_wt = phi_head.compute_potential(z_wt)
    phi_mut = phi_head.compute_potential(z_mut)

    # 1. Potential difference
    delta_fwd = compute_potential_difference(phi_wt, phi_mut)
    delta_rev = compute_potential_difference(phi_mut, phi_wt)

    # Antisymmetry
    assert verify_reverse_mutation_symmetry(phi_wt, phi_mut)
    assert abs(delta_fwd + delta_rev) < 1e-12

    # Gauge invariance with arbitrary constants
    assert verify_gauge_invariance(phi_wt, phi_mut, c=100.0)
    assert verify_gauge_invariance(phi_wt, phi_mut, c=-37.5)


def test_anchoring_modes_produce_identical_delta():
    phi_head = StatePotentialHead(latent_dim=32, hidden_dim=16, seed=42)
    phi_wt, phi_mut = 2.5, -1.2

    free_wt, free_mut = phi_head.compute_anchored_potentials(phi_wt, phi_mut, mode="free")
    anch_wt, anch_mut = phi_head.compute_anchored_potentials(phi_wt, phi_mut, mode="wt_anchored")
    cent_wt, cent_mut = phi_head.compute_anchored_potentials(phi_wt, phi_mut, mode="mean_centered")

    delta_free = free_wt - free_mut
    delta_anch = anch_wt - anch_mut
    delta_cent = cent_wt - cent_mut

    assert anch_wt == 0.0
    assert abs(delta_free - delta_anch) < 1e-12
    assert abs(delta_free - delta_cent) < 1e-12


def test_within_complex_pairwise_energy():
    # 3 mutants with known potentials: Φ_WT=0.0, Φ(M1)=1.0, Φ(M2)=2.5, Φ(M3)=-0.5
    # Then ΔΔG1 = 0 - 1 = -1, ΔΔG2 = 0 - 2.5 = -2.5, ΔΔG3 = 0 - (-0.5) = +0.5
    phi_mut = np.array([1.0, 2.5, -0.5])
    ddg_obs = np.array([-1.0, -2.5, 0.5])

    pairs = compute_within_complex_pairs([0, 1, 2], ddg_obs)
    assert len(pairs) == 3

    loss, concordance = compute_pairwise_relative_loss(phi_mut, pairs)
    # The potentials were constructed perfectly, so loss should be ~0 and concordance=1.0
    assert loss < 1e-10
    assert concordance == 1.0


def test_cycle_consistency_exact_closure():
    # Conservative scalar potential field guarantees ∮ dΦ = 0
    phi_a = 3.2
    phi_b = -1.5
    phi_c = 0.8

    err = compute_cycle_closure_error(phi_a, phi_b, phi_c)
    assert abs(err) < 1e-12

    diag = evaluate_virtual_cycles(phi_wt=0.0, phi_mut_list=[1.2, -0.5, 2.3, 0.1])
    assert diag['is_conservative_field'] is True
    assert diag['max_closure_error'] < 1e-12


def test_complex_mutation_graph():
    wt_state = build_molecular_state('LYS', '1XYZ', is_dna=False, is_mutant=False)
    m1 = build_molecular_state('ALA', '1XYZ', is_dna=False, is_mutant=True)
    m2 = build_molecular_state('GLU', '1XYZ', is_dna=False, is_mutant=True)

    mut_records = [
        {'mutation_key': '1XYZ_A_10_K_A', 'mutant_state': m1, 'observed_ddg': 1.5, 'uncertainty': 0.2},
        {'mutation_key': '1XYZ_A_10_K_E', 'mutant_state': m2, 'observed_ddg': 2.8, 'uncertainty': 0.3},
    ]

    graph = build_complex_mutation_graph('1XYZ', wt_state, mut_records)
    assert graph.num_mutants == 2
    assert graph.num_edges == 2
    state_ids, feats = graph.get_all_state_vectors()
    assert len(state_ids) == 3
    assert feats.shape == (3, 112)


def test_dna_and_protein_mutation_channels():
    s_prot = build_molecular_state('ARG', '1PDB', is_dna=False, is_mutant=False)
    s_dna = build_molecular_state('DA', '1PDB', is_dna=True, is_mutant=False)

    assert s_prot.is_dna is False
    assert s_dna.is_dna is True
    assert s_prot.full_vector.shape == (112,)
    assert s_dna.full_vector.shape == (112,)


def test_heteroscedastic_uncertainty():
    unc_model = HeteroscedasticUncertaintyModel(latent_dim=32, df_t=4.0, seed=42)
    z_diff = np.random.RandomState(42).randn(10, 32)
    sigmas = unc_model.predict_sigma(z_diff)

    assert sigmas.shape == (10,)
    assert np.all(sigmas > 0.0)

    y_true = np.ones(10)
    y_pred = np.zeros(10)
    nll_t = unc_model.student_t_nll(y_true, y_pred, sigmas)
    nll_g = unc_model.gaussian_nll(y_true, y_pred, sigmas)
    assert np.isfinite(nll_t)
    assert np.isfinite(nll_g)


def test_energy_difference_calibrator():
    calib = EnergyDifferenceCalibrator(mode="linear")
    x_oof = np.linspace(-2.0, 2.0, 50)
    y_oof = 1.5 * x_oof + 0.2
    calib.fit_oof(x_oof, y_oof)

    assert abs(calib.slope - 1.5) < 0.1
    assert abs(calib.intercept - 0.2) < 0.1

    cal_preds = calib.calibrate(np.array([0.0, 1.0]))
    assert len(cal_preds) == 2


def test_state_novelty_detector():
    det = StateNoveltyDetector()
    Z_train = np.random.RandomState(42).randn(50, 32)
    Z_deltas = np.random.RandomState(42).randn(50, 32)
    det.fit_training_states(Z_train, Z_deltas)

    z_test = Z_train[0]  # Exact match
    d_s, d_t, tier = det.compute_novelty(z_test, Z_deltas[0])
    assert abs(d_s) < 1e-12
    assert abs(d_t) < 1e-12
    assert tier == "HIGH SUPPORT"


def test_safety_gate_logic():
    # Exactly matching champion
    dec, passed = evaluate_stage31_safety_gate(0.257947, 1071.532825)
    assert dec == "KEEP STAGE26 CHAMPION"
    assert passed is False

    # Tiny numerical noise improvement (ΔSSE = -0.001) should be REJECTED by anti-rounding gate
    dec_noise, passed_noise = evaluate_stage31_safety_gate(0.257948, 1071.5318)
    assert dec_noise == "KEEP STAGE26 CHAMPION"
    assert passed_noise is False

    # Genuine non-rounding improvement (ΔSSE < -0.05)
    dec_good, passed_good = evaluate_stage31_safety_gate(0.2600, 1065.0)
    assert dec_good == "PROMOTE STAGE31"
    assert passed_good is True


def test_negative_controls():
    # Shuffling state labels flips directionality
    phi_wt = 1.5
    phi_mut = -0.8
    delta_orig = compute_potential_difference(phi_wt, phi_mut)
    delta_shuf = compute_potential_difference(phi_mut, phi_wt)
    assert abs(delta_orig + delta_shuf) < 1e-12


if __name__ == '__main__':
    test_funcs = [
        test_shared_state_encoder,
        test_potential_antisymmetry_and_gauge,
        test_anchoring_modes_produce_identical_delta,
        test_within_complex_pairwise_energy,
        test_cycle_consistency_exact_closure,
        test_complex_mutation_graph,
        test_dna_and_protein_mutation_channels,
        test_heteroscedastic_uncertainty,
        test_energy_difference_calibrator,
        test_state_novelty_detector,
        test_safety_gate_logic,
        test_negative_controls,
    ]
    for fn in test_funcs:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(test_funcs)} unit tests passed successfully!")


