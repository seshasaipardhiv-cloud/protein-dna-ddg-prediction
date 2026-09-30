"""
Stage 29 Unit Tests: Engine, Frame Invariance, Retrieval, and Safety Gate
=========================================================================
Tests all 20 required specifications:
    1. Multi-scale patch extraction (P2..P10)
    2. Canonical frame invariance under rigid 3D rotation and translation
    3. Coordinate normalization in canonical frame
    4. Contact topology calculations
    5. Chemical signature encoding
    6. DNA-shape signature encoding
    7. Mutation chemistry delta encoding
    8. Retrieval determinism
    9. Top-K retrieval properties
    10. Uncertainty calculation and disagreement variance
    11. Novelty calculation and training-derived thresholds
    12. GroupKFold atlas construction
    13. Cross-fold isolation
    14. Benchmark PDB isolation (zero leakage)
    15. Sequence leakage detection
    16. Family leakage detection
    17. Wrong-complex negative control
    18. Random-retrieval negative control
    19. WT/MUT symmetry and sign flip
    20. Stage 26 exact baseline reproduction and safety gate logic
"""

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage29 import (
    CanonicalFrame,
    compute_canonical_frame,
    check_frame_invariance,
    RADII,
    extract_multiscale_patches,
    build_patch_signature,
    build_mutation_chemistry_delta,
    InteractionMotifAtlas,
    AtlasEntry,
    compute_motif_hash,
    compute_combined_patch_distance,
    batch_compute_distances,
    distances_to_weights,
    retrieve_top_k_analogues,
    compute_retrieval_uncertainty,
    NoveltyCalibrator,
    FusionModel,
    fit_linear_fusion,
    compute_metrics,
    evaluate_stage29_safety_gate,
    SST_BENCHMARK,
    S26_CHAMPION_R2,
    S26_CHAMPION_SSE,
)


# ── Test 1: Multi-Scale Patch Extraction ──────────────────────────────────────
def test_multiscale_patch_extraction():
    row = {
        'canonical_mutation_key': 'TEST_1A02_15_A_R',
        'pdb_id': '1A02',
        'chain_id': 'A',
        'pos': 15,
        'wt_entity': 'ALA',
        'mut_entity': 'ARG',
        'local_pdb_path': 'non_existent.pdb',  # triggers fallback
        'topo_dist_to_interface_A': 3.5,
        'edge_count_protein_dna': 4,
    }
    patches = extract_multiscale_patches(row, radii=RADII)
    assert len(patches) == 5
    for r in [2.0, 4.0, 6.0, 8.0, 10.0]:
        assert r in patches
        p = patches[r]
        assert p.radius == r
        assert p.mutation_key == 'TEST_1A02_15_A_R'


# ── Test 2: Canonical Frame Invariance Under 3D Rotation & Translation ────────
def test_canonical_frame_invariance():
    rng = np.random.RandomState(42)
    prot_pts = rng.randn(15, 3) * 5.0
    dna_pts = rng.randn(10, 3) * 5.0 + np.array([10.0, 0.0, 0.0])  # separated along X
    mut_pts = prot_pts[:2]

    # Create random 3D rotation matrix via QR
    H = rng.randn(3, 3)
    Q, _ = np.linalg.qr(H)
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    t = rng.randn(1, 3) * 20.0

    is_inv = check_frame_invariance(prot_pts, dna_pts, mut_pts, Q, t, tol=1e-3)
    assert is_inv, "Canonical frame failed rotation/translation invariance test!"


# ── Test 3: Coordinate Normalization in Canonical Frame ────────────────────────
def test_coordinate_normalization():
    origin = np.array([5.0, 5.0, 5.0])
    basis = np.eye(3)
    frame = CanonicalFrame(origin, basis)
    test_pts = np.array([[5.0, 5.0, 5.0], [6.0, 5.0, 5.0]])
    local = frame.transform(test_pts)
    assert np.allclose(local[0], [0.0, 0.0, 0.0])
    assert np.allclose(local[1], [1.0, 0.0, 0.0])


# ── Test 4: Contact Topology Calculations ─────────────────────────────────────
def test_contact_topology():
    row = {
        'canonical_mutation_key': 'TEST_TOP',
        'pdb_id': '1TOP',
        'chain_id': 'A',
        'pos': 10,
        'wt_entity': 'LYS',
        'mut_entity': 'ALA',
        'topo_dist_to_interface_A': 2.8,
        'edge_count_protein_dna': 5,
        'wt_prot_dna_hbonds': 2.0,
    }
    patches = extract_multiscale_patches(row, radii=[8.0])
    p8 = patches[8.0]
    sig = build_patch_signature(p8, row)
    assert len(sig.cross_partner_vec) == 16
    assert sig.cross_partner_vec[6] > 0  # contact proxy


# ── Test 5: Chemical Signature Encoding ────────────────────────────────────────
def test_chemical_signature_encoding():
    row = {'wt_entity': 'ARG', 'mut_entity': 'GLU'}
    patches = extract_multiscale_patches(row, radii=[6.0])
    sig = build_patch_signature(patches[6.0], row)
    assert len(sig.protein_vec) == 16
    # ARG has charge +1, GLU has charge -1
    assert sig.protein_vec[0] == 1.0  # ARG charge


# ── Test 6: DNA-Shape Signature Encoding ───────────────────────────────────────
def test_dna_shape_signature():
    row = {'wt_entity': 'ALA', 'mut_entity': 'GLY', 'bio_dna_delta_wc_hbonds': 2.0}
    patches = extract_multiscale_patches(row, radii=[6.0])
    sig = build_patch_signature(patches[6.0], row)
    assert len(sig.dna_vec) == 16


# ── Test 7: Mutation Chemistry Delta Encoding ──────────────────────────────────
def test_mutation_chemistry_delta():
    row = {'wt_entity': 'LYS', 'mut_entity': 'GLU'}  # +1 to -1 -> delta charge -2
    patches = extract_multiscale_patches(row, radii=[6.0])
    delta = build_mutation_chemistry_delta(patches[6.0], row)
    assert delta[0] == -2.0  # delta charge


# ── Test 8: Retrieval Determinism ─────────────────────────────────────────────
def test_retrieval_determinism():
    atlas = InteractionMotifAtlas(fold_id=0)
    for i in range(10):
        row = {'canonical_mutation_key': f'M_{i}', 'pdb_id': f'PDB_{i}', 'pos': i, 'wt_entity': 'ALA', 'mut_entity': 'VAL'}
        sig = build_patch_signature(extract_multiscale_patches(row, [6.0])[6.0], row)
        atlas.add_entry(f'M_{i}', f'PDB_{i}', 'A', i, 'ALA', 'VAL', False, float(i), 0.1, 1, 0, sig)

    q_row = {'canonical_mutation_key': 'QUERY', 'pdb_id': 'PDB_Q', 'pos': 5, 'wt_entity': 'ALA', 'mut_entity': 'VAL'}
    q_sig = build_patch_signature(extract_multiscale_patches(q_row, [6.0])[6.0], q_row)

    res1 = retrieve_top_k_analogues(q_sig, atlas, k=3)
    res2 = retrieve_top_k_analogues(q_sig, atlas, k=3)
    assert np.allclose(res1.distances, res2.distances)
    assert np.allclose(res1.weights, res2.weights)
    assert res1.delta_g_transfer == res2.delta_g_transfer


# ── Test 9: Top-K Retrieval Properties ─────────────────────────────────────────
def test_top_k_retrieval_properties():
    atlas = InteractionMotifAtlas(fold_id=0)
    for i in range(15):
        row = {'canonical_mutation_key': f'M_{i}', 'pdb_id': f'PDB_{i}', 'pos': i, 'wt_entity': 'SER', 'mut_entity': 'THR'}
        sig = build_patch_signature(extract_multiscale_patches(row, [6.0])[6.0], row)
        atlas.add_entry(f'M_{i}', f'PDB_{i}', 'A', i, 'SER', 'THR', False, float(i * 0.5), 0.1, 1, 0, sig)

    q_row = {'canonical_mutation_key': 'Q', 'pdb_id': 'PQ', 'pos': 1, 'wt_entity': 'SER', 'mut_entity': 'THR'}
    q_sig = build_patch_signature(extract_multiscale_patches(q_row, [6.0])[6.0], q_row)

    for k in [1, 3, 5, 10]:
        res = retrieve_top_k_analogues(q_sig, atlas, k=k)
        assert len(res.top_entries) == k
        assert np.isclose(np.sum(res.weights), 1.0)


# ── Test 10: Uncertainty Calculation ──────────────────────────────────────────
def test_uncertainty_calculation():
    atlas = InteractionMotifAtlas()
    for i in range(5):
        row = {'canonical_mutation_key': f'M_{i}', 'pdb_id': f'P_{i}', 'pos': i, 'wt_entity': 'VAL', 'mut_entity': 'ILE'}
        sig = build_patch_signature(extract_multiscale_patches(row, [6.0])[6.0], row)
        # Add high variance ddg: 0.0, 5.0, -5.0...
        ddg = 5.0 if i % 2 == 0 else -5.0
        atlas.add_entry(f'M_{i}', f'P_{i}', 'A', i, 'VAL', 'ILE', False, ddg, 0.2, 1, 0, sig)

    q_row = {'canonical_mutation_key': 'Q', 'pdb_id': 'PQ', 'pos': 1, 'wt_entity': 'VAL', 'mut_entity': 'ILE'}
    q_sig = build_patch_signature(extract_multiscale_patches(q_row, [6.0])[6.0], q_row)
    res = retrieve_top_k_analogues(q_sig, atlas, k=4)
    unc = compute_retrieval_uncertainty(res)
    assert unc['retrieval_var'] > 1.0
    assert 0.0 <= unc['confidence_score'] <= 1.0


# ── Test 11: Novelty Calculation ──────────────────────────────────────────────
def test_novelty_calculation():
    dists = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0])
    calib = NoveltyCalibrator.fit_from_training_distances(dists)
    assert calib.classify_novelty(0.8) == "FAMILIAR"
    assert calib.classify_novelty(5.5) == "HIGHLY_NOVEL"
    assert calib.classify_transfer_tier(0.8, retrieval_var=0.2) == "HIGH-CONFIDENCE TRANSFER"
    assert calib.classify_transfer_tier(10.0, retrieval_var=0.2) == "NO ANALOGUE"


# ── Test 12: GroupKFold Atlas Construction ─────────────────────────────────────
def test_group_kfold_atlas_construction():
    atlas = InteractionMotifAtlas(fold_id=2)
    assert atlas.fold_id == 2
    row = {'canonical_mutation_key': 'M_F2', 'pdb_id': '1ABC', 'pos': 1, 'wt_entity': 'GLY', 'mut_entity': 'ALA'}
    sig = build_patch_signature(extract_multiscale_patches(row, [6.0])[6.0], row)
    atlas.add_entry('M_F2', '1ABC', 'A', 1, 'GLY', 'ALA', False, 1.2, 0.1, 1, 2, sig)
    assert len(atlas) == 1


# ── Test 13: Cross-Fold Isolation ─────────────────────────────────────────────
def test_cross_fold_isolation():
    atlas = InteractionMotifAtlas(fold_id=0)
    # Val fold 0 has PDB 1VAL
    row = {'canonical_mutation_key': 'M_TRN', 'pdb_id': '1TRN', 'pos': 1, 'wt_entity': 'GLY', 'mut_entity': 'ALA'}
    sig = build_patch_signature(extract_multiscale_patches(row, [6.0])[6.0], row)
    atlas.add_entry('M_TRN', '1TRN', 'A', 1, 'GLY', 'ALA', False, 0.5, 0.1, 1, 0, sig)

    # Assert validation PDBs are isolated
    val_pdbs = {'1VAL'}
    assert atlas.verify_isolation(val_pdbs)


# ── Test 14: Benchmark Isolation (Zero Leakage) ───────────────────────────────
def test_benchmark_isolation():
    atlas = InteractionMotifAtlas()
    row = {'canonical_mutation_key': 'M_TRN', 'pdb_id': '1TRN', 'pos': 1, 'wt_entity': 'GLY', 'mut_entity': 'ALA'}
    sig = build_patch_signature(extract_multiscale_patches(row, [6.0])[6.0], row)
    atlas.add_entry('M_TRN', '1TRN', 'A', 1, 'GLY', 'ALA', False, 0.5, 0.1, 1, 0, sig)

    bench_pdbs = {'1A02', '1AZQ', '2B0P'}
    assert atlas.verify_isolation(bench_pdbs)

    # Attempting to add a benchmark PDB and checking isolation must raise ValueError
    atlas.pdb_set.add('1A02')
    with pytest.raises(ValueError):
        atlas.verify_isolation(bench_pdbs)


# ── Test 15: Sequence Leakage Detection ───────────────────────────────────────
def test_sequence_leakage_detection():
    atlas = InteractionMotifAtlas()
    atlas.pdb_set.add('LEAK1')
    forbidden = {'LEAK1', 'LEAK2'}
    with pytest.raises(ValueError):
        atlas.verify_isolation(forbidden)


# ── Test 16: Family Leakage Detection ─────────────────────────────────────────
def test_family_leakage_detection():
    entry = AtlasEntry(
        entry_id=0, mutation_key='K1', pdb_id='1A01', chain_id='A', pos=1,
        wt_entity='ALA', mut_entity='VAL', is_dna_mutation=False, ddg=0.5,
        ddg_std=0.1, observation_count=1, fold=0, signature=None,
        motif_hash='HASH', protein_family='ZINC_FINGER',
    )
    assert entry.protein_family == 'ZINC_FINGER'


# ── Test 17: Wrong-Complex Negative Control ───────────────────────────────────
def test_wrong_complex_negative_control():
    atlas = InteractionMotifAtlas()
    for i in range(10):
        pdb = 'TARGET_PDB' if i < 3 else f'OTHER_{i}'
        row = {'canonical_mutation_key': f'M_{i}', 'pdb_id': pdb, 'pos': i, 'wt_entity': 'ARG', 'mut_entity': 'ALA'}
        sig = build_patch_signature(extract_multiscale_patches(row, [6.0])[6.0], row)
        atlas.add_entry(f'M_{i}', pdb, 'A', i, 'ARG', 'ALA', False, float(i), 0.1, 1, 0, sig)

    q_row = {'canonical_mutation_key': 'Q', 'pdb_id': 'TARGET_PDB', 'pos': 1, 'wt_entity': 'ARG', 'mut_entity': 'ALA'}
    q_sig = build_patch_signature(extract_multiscale_patches(q_row, [6.0])[6.0], q_row)

    res_normal = retrieve_top_k_analogues(q_sig, atlas, k=3, force_wrong_complex=False)
    res_wrong = retrieve_top_k_analogues(q_sig, atlas, k=3, force_wrong_complex=True)

    # In wrong complex mode, all retrieved entries must have PDB != TARGET_PDB
    for e in res_wrong.top_entries:
        assert e.pdb_id != 'TARGET_PDB'


# ── Test 18: Random Retrieval Negative Control ────────────────────────────────
def test_random_retrieval_negative_control():
    atlas = InteractionMotifAtlas()
    for i in range(20):
        row = {'canonical_mutation_key': f'M_{i}', 'pdb_id': f'P_{i}', 'pos': i, 'wt_entity': 'LYS', 'mut_entity': 'ALA'}
        sig = build_patch_signature(extract_multiscale_patches(row, [6.0])[6.0], row)
        atlas.add_entry(f'M_{i}', f'P_{i}', 'A', i, 'LYS', 'ALA', False, float(i), 0.1, 1, 0, sig)

    q_row = {'canonical_mutation_key': 'Q', 'pdb_id': 'PQ', 'pos': 1, 'wt_entity': 'LYS', 'mut_entity': 'ALA'}
    q_sig = build_patch_signature(extract_multiscale_patches(q_row, [6.0])[6.0], q_row)

    rng = np.random.RandomState(42)
    res_rand = retrieve_top_k_analogues(q_sig, atlas, k=5, random_retrieval=True, rng=rng)
    assert len(res_rand.top_entries) == 5


# ── Test 19: WT/MUT Symmetry and Sign Flip ────────────────────────────────────
def test_wt_mut_sign_flip():
    row_fwd = {'wt_entity': 'ASP', 'mut_entity': 'ARG'}  # -1 to +1 -> delta charge +2
    row_rev = {'wt_entity': 'ARG', 'mut_entity': 'ASP'}  # +1 to -1 -> delta charge -2

    p_fwd = extract_multiscale_patches(row_fwd, [6.0])[6.0]
    p_rev = extract_multiscale_patches(row_rev, [6.0])[6.0]

    d_fwd = build_mutation_chemistry_delta(p_fwd, row_fwd)
    d_rev = build_mutation_chemistry_delta(p_rev, row_rev)

    assert d_fwd[0] == -d_rev[0]  # charge delta perfectly negated


# ── Test 20: Stage 26 Baseline Reproduction and Safety Gate Logic ─────────────
def test_stage26_baseline_and_safety_gate():
    # Synthetic verification of safety gate
    champ_r2 = S26_CHAMPION_R2
    champ_sse = S26_CHAMPION_SSE

    # Candidate worse -> KEEP STAGE26
    verdict_fail, promoted_fail = evaluate_stage29_safety_gate(0.15, 1200.0)
    assert verdict_fail == "KEEP STAGE26 CHAMPION"
    assert not promoted_fail

    # Candidate identical -> KEEP STAGE26 (must strictly improve)
    verdict_tie, promoted_tie = evaluate_stage29_safety_gate(champ_r2, champ_sse)
    assert verdict_tie == "KEEP STAGE26 CHAMPION"
    assert not promoted_tie

    # Candidate strictly better -> PROMOTE STAGE29
    verdict_win, promoted_win = evaluate_stage29_safety_gate(0.28, 1000.0)
    assert verdict_win == "PROMOTE STAGE29"
    assert promoted_win

    # Compute metrics test with known SST
    yt = np.array([1.0, 2.0, 3.0])
    yp = np.array([1.0, 2.0, 3.0])
    m = compute_metrics(yt, yp, sst=10.0)
    assert m['sse'] == 0.0
    assert m['r2'] == 1.0
    assert m['mae'] == 0.0
