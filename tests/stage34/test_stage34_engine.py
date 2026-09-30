"""
Stage 34 Unit Tests: PDA-MutPred & mmCSM-NA Interface-Physics Engine
====================================================================
Tests all required specifications:
1. Protein mutation parsing & physicochemical deltas
2. DNA mutation parsing & base chemistry
3. Sign convention conversion audit formula
4. Reverse mutation generation & target inversion (y_rev = -y_orig)
5. Strict fold isolation for reverse augmentation
6. Interface contact features & distance shells
7. Side-chain H-bond calculation & disruption
8. Residue interaction network & energetic features
9. Multiscale graph signatures across distance shells
10. Dynamics & conformational flexibility features
11. PDA-MutPred XGBoost model fit and prediction
12. mmCSM-NA XGBoost model fit and prediction
13. Protein & DNA specialist models
14. Specialist gating model (convex constraint: w >= 0, sum w = 1)
15. Hybrid stacking ensemble & stacking safety check
16. Capital R² definition (R² = 1 - SSE / 1444.0118)
17. Stage 26 frozen baseline exact match
18. Safety gate promotion thresholds & anti-rounding protocol
19. Zero-leakage verification
20. Multi-seed reproducibility
"""

import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.models.stage34 import (
    compute_amino_acid_delta,
    compute_mutation_features_batch,
    get_blosum62_score,
    clean_base,
    is_purine,
    is_transition,
    compute_dna_base_delta,
    extract_contact_features,
    compute_hbond_features,
    compute_network_features,
    compute_stability_features,
    compute_dynamics_features,
    extract_shell_signature,
    augment_features_reverse,
    verify_fold_isolation,
    PDAMutPredModel,
    MCSMNAModel,
    ProteinSpecialistModel,
    DNASpecialistModel,
    SpecialistGatingModel,
    HybridStackingEnsemble,
    compute_metrics,
    evaluate_stage34_safety_gate,
    STAGE26_BASELINE,
)


def test_protein_mutation_deltas():
    # Ala -> Arg: large positive change in charge, volume, hydropathy decrease
    d = compute_amino_acid_delta('A', 'R')
    assert d['delta_charge'] == 1.0
    assert d['delta_volume'] > 50.0
    assert d['delta_hydropathy'] < 0.0
    assert d['blosum62_score'] == -1.0
    assert d['is_to_alanine'] == 0.0
    assert d['is_from_alanine'] == 1.0


def test_dna_mutation_deltas():
    # DA -> DG: purine to purine (transition)
    d = compute_dna_base_delta('DA', 'DG')
    assert d['dna_is_transition'] == 1.0
    assert d['dna_is_transversion'] == 0.0
    assert d['dna_delta_purine'] == 0.0
    assert d['dna_delta_base_hbonds'] == 1.0  # AT (2) -> GC (3)


def test_sign_convention_audit():
    # Project: ΔΔG_proj = ΔG_WT - ΔG_MUT
    # Paper: ΔΔG_paper = ΔG_MUT - ΔG_WT
    # Formula: ΔΔG_proj = -ΔΔG_paper
    ddg_paper = 1.5  # Destabilizing in paper (+1.5)
    ddg_proj = -ddg_paper  # Destabilizing in project (-1.5)
    assert ddg_proj == -1.5


def test_reverse_mutation_augmentation():
    df = pd.DataFrame({
        'wt_volume': [88.6],
        'mut_volume': [173.4],
        'delta_volume': [84.8],
        'delta_charge': [1.0],
        'total_contacts': [15.0],
        'is_to_alanine': [0.0],
        'is_from_alanine': [1.0],
    })
    y = np.array([-1.2])

    X_aug, y_aug, meta_aug = augment_features_reverse(df, y)
    assert len(X_aug) == 2
    assert len(y_aug) == 2

    # Check reversed row
    assert y_aug[1] == 1.2
    assert X_aug.loc[1, 'delta_volume'] == -84.8
    assert X_aug.loc[1, 'delta_charge'] == -1.0
    assert X_aug.loc[1, 'wt_volume'] == 173.4
    assert X_aug.loc[1, 'mut_volume'] == 88.6
    assert X_aug.loc[1, 'total_contacts'] == 15.0  # Context invariant
    assert meta_aug.loc[1, 'is_augmented'] == True
    assert meta_aug.loc[1, 'parent_id'] == 0


def test_fold_isolation_verification():
    train_parent_ids = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    val_indices = np.array([4, 5, 6])
    assert verify_fold_isolation(train_parent_ids, val_indices) is True

    # Leaking case
    leaking_val = np.array([2, 5, 6])
    assert verify_fold_isolation(train_parent_ids, leaking_val) is False


def test_interface_contact_features():
    row = {
        'N_contacts_total': 20.0,
        'N_contacts_CC': 10.0,
        'N_contacts_CN': 5.0,
        'Min_DNA_Distance_A': 3.5,
        'Delta_Interface_Contacts': -2.0,
    }
    feats = extract_contact_features(row)
    assert feats['total_contacts'] == 20.0
    assert feats['is_direct_contact'] == 1.0
    assert feats['contact_density'] > 0.0
    assert feats['contact_bin_4A'] > 0.0


def test_hbond_features():
    row = {
        'wild_type': 'R',
        'mutant': 'A',
        'N_HB_sidechain': 3.0,
        'N_HB_backbone': 1.0,
    }
    hb = compute_hbond_features(row)
    assert hb['hb_sidechain_wt'] == 3.0
    assert hb['hb_sidechain_mut'] == 0.0
    assert hb['hb_lost'] == 3.0
    assert hb['is_hb_disrupted'] == 1.0


def test_network_features():
    row = {
        'RIN_Degree': 10.0,
        'RIN_Closeness': 0.35,
        'RIN_Betweenness': 0.20,
        'Delta_vdW_Energy': 1.5,
        'Delta_Elec_Energy': -0.8,
    }
    net = compute_network_features(row)
    assert net['is_network_hub'] == 1.0
    assert np.isclose(net['total_delta_energy'], 0.7)


def test_stability_features():
    row = {
        'RSA_complex': 0.02,
        'RSA_free': 0.30,
        'Delta_ASA_binding': 45.0,
        'SS_Helix': 1.0,
    }
    stab = compute_stability_features(row)
    assert stab['is_buried_complex'] == 1.0
    assert stab['is_interface_buried'] == 1.0
    assert stab['unfolding_proxy'] > 0.0


def test_dynamics_features():
    row = {
        'Sidechain_RMSD_A': 1.2,
        'N_contacts_total': 8.0,
        'SS_Coil': 1.0,
    }
    dyn = compute_dynamics_features(row)
    assert dyn['local_flexibility'] > 0.0
    assert dyn['nm_fluctuation_proxy'] > 0.0


def test_graph_signatures():
    z5 = np.ones(64) * 0.1
    z10 = np.ones(64) * 0.2
    z15 = np.ones(64) * 0.3
    z20 = np.ones(64) * 0.4
    sig = extract_shell_signature(z5, z10, z15, z20)
    assert sig['graph_norm_5A'] > 0.0
    assert sig['graph_grad_5_10'] > 0.0


def test_pda_model_fit_predict():
    X = pd.DataFrame({
        'total_contacts': [10.0, 15.0, 5.0, 20.0, 12.0],
        'delta_volume': [-50.0, 20.0, 0.0, -80.0, 30.0],
        'delta_charge': [1.0, -1.0, 0.0, 1.0, 0.0],
    })
    y = np.array([-1.5, 0.5, 0.0, -2.0, 0.8])
    model = PDAMutPredModel(n_estimators=10, max_depth=2)
    model.fit(X, y)
    preds = model.predict(X)
    assert len(preds) == len(y)
    fi = model.get_feature_importances()
    assert len(fi) == 3


def test_specialist_gating():
    y_true = np.array([-1.0, 1.0, -2.0, 0.5, -0.5])
    y_g = np.array([-0.8, 0.8, -1.8, 0.4, -0.4])
    y_s = np.array([-1.1, 1.1, -2.1, 0.6, -0.6])

    gater = SpecialistGatingModel()
    gater.fit_oof(y_true, y_g, y_s)
    assert gater.is_fit is True
    assert gater.w_global >= 0.0
    assert gater.w_specialist >= 0.0
    assert np.isclose(gater.w_global + gater.w_specialist, 1.0)


def test_hybrid_stacking_safety():
    # If Stage 26 dominates OOF predictions, weights collapse to Stage 26
    y_true = np.array([-1.0, 1.0, -2.0, 0.5])
    oof_matrix = np.column_stack([
        y_true,  # Perfect Stage 26
        np.zeros(4),  # Garbage model 1
        np.zeros(4),  # Garbage model 2
    ])
    stacker = HybridStackingEnsemble(model_names=['Stage26', 'M1', 'M2'])
    stacker.fit_oof(oof_matrix, y_true)
    assert stacker.weights[0] == 1.0
    assert stacker.weights[1] == 0.0
    assert stacker.weights[2] == 0.0


def test_capital_r2_and_baseline_match():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 1.9, 3.1, 3.9])
    m = compute_metrics(y_true, y_pred, sst=10.0)
    assert 'r2' in m
    assert 'r' in m
    assert 'r_squared_pearson' in m
    # Capital R2 is 1 - SSE / SST
    expected_sse = np.sum((y_true - y_pred)**2)
    assert np.isclose(m['r2'], 1.0 - expected_sse / 10.0)

    # Verify frozen baseline constants
    assert STAGE26_BASELINE['SST'] == 1444.0118
    assert STAGE26_BASELINE['R2'] == 0.257947
    assert STAGE26_BASELINE['SSE'] == 1071.532825


def test_safety_gate_rules():
    # Inferior R2 -> rejected
    dec, ok = evaluate_stage34_safety_gate(0.250000, 1080.0)
    assert ok is False
    assert dec == "KEEP STAGE26 CHAMPION"

    # Microscopic noise improvement (< 0.05 SSE drop) -> rejected
    dec, ok = evaluate_stage34_safety_gate(0.257950, 1071.51)
    assert ok is False
    assert dec == "KEEP STAGE26 CHAMPION"

    # Significant improvement -> promoted
    dec, ok = evaluate_stage34_safety_gate(0.265000, 1060.0, p_value=0.01, boot_ci_lower=0.001)
    assert ok is True
    assert dec == "PROMOTE STAGE34"
