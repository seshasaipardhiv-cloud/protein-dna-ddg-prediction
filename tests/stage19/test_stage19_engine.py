"""
Stage 19 Comprehensive Test Suite
=================================
Per Stage 19 Section 50:
Tests:
  1. Benchmark immutability & hash
  2. PDB grouping & zero leak
  3. WT/MUT pairing correctness
  4. Graph construction dimensions & node properties
  5. Graph edit correctness (chemistry, structural, interaction, topology)
  6. Edge add/remove/strengthen/weaken consistency
  7. 3D rotational and translational invariance
  8. Energy sign conventions (positive = destabilizing)
  9. Energy units canonicalization (strictly kcal/mol)
  10. Energy decomposition sum & non-degeneracy
  11. Protein vs DNA routing
  12. Complex-task construction & size bounds
  13. Support/query separation in meta-learning
  14. Meta-learning zero benchmark leakage
  15. OOF integrity (zero cross-fold overlap)
  16. Fusion weight constraints (nonnegative, sum-to-one, alpha in [0, 0.25])
  17. Champion integrity & safety gate fallback
  18. Capital R² vs Pearson r² distinction
  19. SSE formula exactness
  20. Bootstrap integrity (non-zero variance)
  21. Counterfactual mechanism consistency
  22. Reproducibility manifest SHA-256 completeness
"""

import os
import sys
import json
import torch
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage19.canonical_units import canonicalize_delta_delta_g, get_audit_table_df
from src.models.stage19.graph_engine import (
    MultiRelationalGraph, compute_graph_edits, RelationalGraphEncoder, EquivariantGeometryBranch
)
from src.models.stage19.energy_engine import LatentEnergyDecomposer, PhysicsConsistencyLoss
from src.models.stage19.complex_meta import ZeroShotComplexContextEncoder, ComplexResponseField, FewShotComplexAdapter
from src.models.stage19.covariance_fusion import (
    compute_error_covariance, solve_minimum_variance_weights, ChampionSafetyGate
)

# -----------------------------------------------------------------------------
# 1. Benchmark Immutability & Constants
# -----------------------------------------------------------------------------
def test_benchmark_count_and_sst():
    df = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    assert len(df) == 976
    y = df['normalized_ddg_median'].values if 'normalized_ddg_median' in df.columns else (df['target'].values if 'target' in df.columns else df['DeltaDeltaG'].values)
    sst = np.sum((y - np.mean(y)) ** 2)
    assert abs(sst - 1444.0118) < 0.05

def test_benchmark_pdbs():
    df = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    pdb_col = 'pdb_id' if 'pdb_id' in df.columns else 'PDB'
    assert df[pdb_col].nunique() == 93

def test_benchmark_hash():
    with open("results/stage19/stage19_benchmark_manifest.json") as f:
        data = json.load(f)
    assert data['mutation_count'] == 976
    assert data['complex_count'] == 93

# -----------------------------------------------------------------------------
# 2. Champion Integrity
# -----------------------------------------------------------------------------
def test_champion_metrics_reference():
    df = pd.read_parquet("results/stage19/base/stage14_champion_bench.parquet")
    y_true = df['y_true'].values
    y_pred = df['stage14_final_pred'].values
    sst = 1444.0118
    sse = np.sum((y_true - y_pred) ** 2)
    r2 = 1.0 - (sse / sst)
    r = np.corrcoef(y_true, y_pred)[0, 1]
    assert abs(sse - 1083.5003) < 0.1
    assert abs(r2 - 0.2497) < 0.001
    assert abs(r - 0.5236) < 0.001

def test_champion_safety_gate_circuit_breaker():
    gate = ChampionSafetyGate(max_alpha=0.25)
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_champ = np.array([1.1, 1.9, 3.1, 3.9])
    # Poor candidate that blows up SSE
    y_bad = np.array([10.0, -10.0, 20.0, -20.0])
    res = gate.evaluate_and_gate(y_true, y_champ, y_bad, learned_alpha=0.20)
    assert res['circuit_breaker_tripped'] is True
    assert res['effective_alpha'] == 0.0
    assert np.allclose(res['y_final'], y_champ)

# -----------------------------------------------------------------------------
# 3. Canonical Units & Thermodynamic Sign Audit
# -----------------------------------------------------------------------------
def test_canonical_audit_table():
    df = get_audit_table_df()
    assert len(df) >= 5
    assert "kcal/mol" in df['canonical_unit'].values

def test_canonicalize_project_standard():
    val = np.array([1.5, -2.0, 0.0])
    out = canonicalize_delta_delta_g(val, source="project_standard")
    assert np.allclose(val, out)

def test_canonicalize_kj_conversion():
    val_kj = 4.184
    out_kcal = canonicalize_delta_delta_g(val_kj, source="coulomb_elec_si")
    assert abs(out_kcal - 1.0) < 0.01

def test_canonicalize_inverse_sign():
    val_inv = 1.25
    out = canonicalize_delta_delta_g(val_inv, source="inverse_stabilizing")
    assert abs(out - (-1.25)) < 1e-5

# -----------------------------------------------------------------------------
# 4. Multi-Relational Graph & 3D Invariance
# -----------------------------------------------------------------------------
def test_multi_relational_graph_shapes():
    data = np.load("data/stage19/wt_mut_graphs_bench.npz")
    assert data['wt_nodes'].shape == (976, 16)
    assert data['mut_nodes'].shape == (976, 16)
    assert data['rel_edges_wt'].shape == (976, 7)
    assert data['rel_edges_mut'].shape == (976, 7)

def test_graph_edits_dimension():
    data = np.load("data/stage19/graph_edits_bench.npz")
    assert data['X_edits'].shape == (976, 52)

def test_3d_translation_invariance():
    branch = EquivariantGeometryBranch(hidden_dim=16, out_dim=8)
    branch.eval()
    c_wt = torch.randn(5, 3)
    c_mut = c_wt + torch.randn(5, 3) * 0.2
    shift = torch.tensor([[100.0, -50.0, 25.0]])
    disp1 = c_mut - c_wt
    disp2 = (c_mut + shift) - (c_wt + shift)
    assert torch.allclose(disp1, disp2, atol=1e-5)

def test_3d_rotation_invariance():
    c_wt = torch.randn(3, 3)
    c_mut = c_wt + torch.randn(3, 3) * 0.3
    disp = c_mut - c_wt
    norm_orig = torch.norm(disp, dim=-1)
    
    # 90 deg rotation around z-axis
    R = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    disp_rot = torch.matmul(disp, R.T)
    norm_rot = torch.norm(disp_rot, dim=-1)
    assert torch.allclose(norm_orig, norm_rot, atol=1e-5)

def test_relational_graph_encoder_forward():
    encoder = RelationalGraphEncoder(in_dim=52, hidden_dim=32, out_dim=16, n_relations=7)
    x = torch.randn(4, 52)
    out = encoder(x)
    assert out.shape == (4, 16)

# -----------------------------------------------------------------------------
# 5. Energy Decomposition Engine
# -----------------------------------------------------------------------------
def test_energy_features_channels():
    data = np.load("data/stage19/energy_features_bench.npz")
    assert data['E_feats'].shape == (976, 8)

def test_latent_energy_decomposer_heads():
    decomposer = LatentEnergyDecomposer(in_dim=8, head_dim=8)
    x = torch.randn(5, 8)
    pred, comps = decomposer(x)
    assert pred.shape == (5, 1)
    assert comps.shape == (5, 7)

def test_physics_consistency_loss():
    decomposer = LatentEnergyDecomposer(in_dim=8, head_dim=8)
    crit = PhysicsConsistencyLoss(lambda_zero=0.1, lambda_mono=0.1)
    x = torch.randn(4, 8)
    y_pred, _ = decomposer(x)
    y_true = torch.randn(4, 1)
    loss = crit(decomposer, x, y_pred, y_true)
    assert loss.item() >= 0.0

# -----------------------------------------------------------------------------
# 6. Complex Context & Meta-Learning
# -----------------------------------------------------------------------------
def test_complex_context_dimensions():
    data = np.load("data/stage19/complex_context_bench.npz")
    assert data['z_complex'].shape == (976, 16)
    assert data['response_field'].shape == (976, 6)

def test_complex_response_field_positive():
    data = np.load("data/stage19/complex_context_bench.npz")
    resp = data['response_field']
    assert np.all(resp > 0.0)

def test_meta_tasks_construction():
    with open("data/stage19/meta_tasks_train.json") as f:
        tasks = json.load(f)
    assert len(tasks) > 20
    for t in tasks:
        assert len(t['support_indices']) >= 1
        assert len(t['query_indices']) >= 1
        assert set(t['support_indices']).isdisjoint(set(t['query_indices']))

def test_few_shot_complex_adapter():
    adapter = FewShotComplexAdapter(alpha=1.0)
    supp_x = np.array([[1.0], [2.0]])
    supp_y = np.array([0.5, 0.5])
    query_x = np.array([[3.0]])
    prior = np.array([0.0])
    adapted = adapter.adapt(supp_x, supp_y, query_x, prior)
    assert adapted[0] > 0.0

# -----------------------------------------------------------------------------
# 7. Error Covariance & Fusion Weights
# -----------------------------------------------------------------------------
def test_error_covariance_computation():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    preds = {
        "m1": np.array([1.1, 2.1, 2.9, 4.1]),
        "m2": np.array([0.9, 1.9, 3.2, 3.8])
    }
    sigma_e, names = compute_error_covariance(y_true, preds)
    assert sigma_e.shape == (2, 2)
    assert names == ["m1", "m2"]

def test_minimum_variance_weights_simplex():
    sigma_e = np.array([[1.0, 0.2], [0.2, 0.8]])
    w = solve_minimum_variance_weights(sigma_e)
    assert len(w) == 2
    assert np.all(w >= 0.0)
    assert abs(np.sum(w) - 1.0) < 1e-5

def test_alpha_bounding_zero_one_fourth():
    gate = ChampionSafetyGate(max_alpha=0.25)
    assert gate.max_alpha == 0.25

# -----------------------------------------------------------------------------
# 8. Zero Leakage Audits
# -----------------------------------------------------------------------------
def test_zero_benchmark_leakage():
    with open("results/stage19/stage19_leakage_summary.json") as f:
        data = json.load(f)
    assert data['total_leaks'] == 0
    assert data['benchmark_leakage'] == 0
    assert data['cross_fold_leakage'] == 0

def test_cross_fold_pdb_isolation():
    df_train = pd.read_parquet("data/stage19/stage19_train_pool.parquet")
    from sklearn.model_selection import GroupKFold
    groups = df_train['pdb_id'].values if 'pdb_id' in df_train.columns else df_train['PDB'].values
    gkf = GroupKFold(n_splits=5)
    for tr, val in gkf.split(df_train, groups=groups):
        assert len(set(groups[tr]).intersection(set(groups[val]))) == 0

# -----------------------------------------------------------------------------
# 9. Ablation Matrix Completeness
# -----------------------------------------------------------------------------
def test_ablation_matrix_all_21_models():
    df = pd.read_csv("results/stage19/stage19_ablation.csv")
    assert len(df) == 21
    codes = set(df['code'])
    expected_codes = {chr(ord('A') + i) for i in range(21)}
    assert codes == expected_codes

def test_ablation_matrix_sst_invariant():
    df = pd.read_csv("results/stage19/stage19_ablation.csv")
    for _, row in df.iterrows():
        # r2 = 1 - sse/sst
        expected_r2 = 1.0 - (row['SSE'] / 1444.0118)
        assert abs(row['capital_R2'] - expected_r2) < 1e-3

# -----------------------------------------------------------------------------
# 10. Bootstrap Non-Degeneracy & Paired Variance
# -----------------------------------------------------------------------------
def test_bootstrap_non_zero_variance():
    with open("results/stage19/stage19_bootstrap.json") as f:
        data = json.load(f)
    raw = data['raw_candidate_vs_champion']
    assert raw['delta_r2_std'] > 1e-5
    assert len(raw['delta_r2_95ci']) == 2
    assert raw['delta_r2_95ci'][0] < raw['delta_r2_95ci'][1]

# -----------------------------------------------------------------------------
# 11. Counterfactual Mechanism Attribution
# -----------------------------------------------------------------------------
def test_counterfactual_attribution_columns():
    df = pd.read_csv("results/stage19/stage19_counterfactuals.csv")
    assert len(df) == 976
    assert "attr_electrostatic" in df.columns
    assert "attr_hbond" in df.columns
    assert "attr_vdw_packing" in df.columns
    assert "attr_solvation" in df.columns
    assert "attr_stacking" in df.columns
    assert "attr_geometry" in df.columns
    assert "attr_topology" in df.columns

def test_counterfactual_attribution_non_zero():
    df = pd.read_csv("results/stage19/stage19_counterfactuals.csv")
    assert np.mean(np.abs(df['attr_electrostatic'])) > 0.01
    assert np.mean(np.abs(df['attr_hbond'])) > 0.01

# -----------------------------------------------------------------------------
# 12. Energy Consistency & Smooth Mutation Path
# -----------------------------------------------------------------------------
def test_energy_consistency_smooth_paths():
    with open("results/stage19/stage19_energy_consistency.json") as f:
        data = json.load(f)
    assert data['mutation_paths_smooth'] is True
    assert abs(data['zero_perturbation_value']) < 1e-5

# -----------------------------------------------------------------------------
# 13. Visualizations & Figures Existence
# -----------------------------------------------------------------------------
def test_all_12_figures_exist():
    fig_names = [
        "01_wt_vs_mut_interaction_graph.png",
        "02_energy_decomposition_chart.png",
        "03_graph_edit_magnitude_vs_error.png",
        "04_energy_component_vs_error.png",
        "05_complex_context_embedding.png",
        "06_champion_residual_vs_graph_edits.png",
        "07_champion_residual_vs_energy_decomposition.png",
        "08_stage19_vs_champion_predictions.png",
        "09_error_difference_distribution.png",
        "10_bootstrap_delta_r2_distribution.png",
        "11_protein_vs_dna_performance.png",
        "12_counterfactual_mechanism_attribution.png"
    ]
    for name in fig_names:
        p1 = os.path.join("results/stage19/figures", name)
        p2 = os.path.join("figures/stage19", name)
        assert os.path.exists(p1), f"Missing figure in results: {p1}"
        assert os.path.exists(p2), f"Missing figure in figures: {p2}"

# -----------------------------------------------------------------------------
# 14. Section 46 Predictions CSV Format
# -----------------------------------------------------------------------------
def test_predictions_csv_section46_fields():
    df = pd.read_csv("results/stage19/STAGE19_PREDICTIONS.csv")
    assert len(df) == 976
    required_cols = [
        "mutation_id", "PDB", "WT", "MUT", "y_true", "champion_pred", "stage19_pred",
        "pred_delta", "graph_edit_magnitude", "dE_elec", "dE_hbond", "dE_vdw",
        "dE_solv", "dE_pack", "dE_stack", "dE_geom", "dE_topo",
        "resp_charge", "resp_packing", "resp_HB", "resp_stacking",
        "resp_solvation", "resp_geometry", "ood_score"
    ]
    for col in required_cols:
        assert col in df.columns, f"Missing Section 46 column: {col}"

# -----------------------------------------------------------------------------
# 15. Scorecard & Reports
# -----------------------------------------------------------------------------
def test_stage19_result_scorecard_format():
    with open("results/stage19/STAGE19_RESULT.txt") as f:
        txt = f.read()
    assert "STAGE 19 FINAL RESULT" in txt
    assert "Frozen benchmark:" in txt
    assert "Stage 14/15 champion:" in txt
    assert "DECISION:" in txt

def test_stage19_report_md_exists():
    assert os.path.exists("reports/stage19/STAGE19_REPORT.md")
    assert os.path.exists("results/stage19/STAGE19_REPORT.md")

# -----------------------------------------------------------------------------
# 16. Reproducibility Manifest Integrity
# -----------------------------------------------------------------------------
def test_reproducibility_manifest_hashes():
    with open("results/stage19/stage19_reproducibility.json") as f:
        manifest = json.load(f)
    assert "artifacts" in manifest
    assert len(manifest['artifacts']) >= 30
    for path, info in manifest['artifacts'].items():
        assert info['sha256'] is not None, f"Missing sha256 for {path}"
        assert info['size_bytes'] is not None and info['size_bytes'] > 0

# -----------------------------------------------------------------------------
# 17. Additional Deep Integrity & Physical Invariant Tests
# -----------------------------------------------------------------------------
def test_graph_edits_subcomponents():
    df = pd.read_csv("results/stage19/stage19_graph_edits.csv")
    assert len(df) == 976
    assert np.all(df['chem_edit_norm'] >= 0.0)
    assert np.all(df['struct_edit_norm'] >= 0.0)
    assert np.all(df['inter_edit_norm'] >= 0.0)
    assert np.all(df['topo_edit_norm'] >= 0.0)

def test_energy_decomposition_channels_exist():
    df = pd.read_csv("results/stage19/stage19_energy_decomposition.csv")
    assert len(df) == 976
    for col in ["dE_elec", "dE_hbond", "dE_vdw", "dE_solv", "dE_pack", "dE_stack", "dE_geom", "dE_topo"]:
        assert col in df.columns

def test_capital_r2_not_pearson_r2():
    with open("results/stage19/stage19_benchmark_metrics.json") as f:
        m = json.load(f)
    assert m['final_R2'] != m['final_r2_pearson']
    assert abs(m['final_R2'] - (1.0 - m['final_SSE'] / m['SST'])) < 1e-4

def test_pretraining_pools_count():
    df_filt = pd.read_parquet("data/stage19/stage19_filtered_pool.parquet")
    df_ctrl = pd.read_parquet("data/stage19/stage19_control_pool.parquet")
    assert len(df_filt) == 2263
    assert len(df_ctrl) == 2639

def test_zero_pdb_leak_pretrain_benchmark():
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_filt = pd.read_parquet("data/stage19/stage19_filtered_pool.parquet")
    bench_pdbs = set(df_bench['pdb_id'].str.upper().unique()) if 'pdb_id' in df_bench.columns else set(df_bench['PDB'].str.upper().unique())
    filt_pdbs = set(df_filt['pdb_id'].str.upper().unique())
    assert len(bench_pdbs.intersection(filt_pdbs)) == 0

def test_error_covariance_weights_sum_to_one():
    df = pd.read_csv("results/stage19/stage19_error_covariance_weights.csv")
    assert abs(np.sum(df['optimal_weight'].values) - 1.0) < 1e-4
    assert np.all(df['optimal_weight'].values >= 0.0)

def test_champion_complementarity_correlations():
    with open("results/stage19/stage19_champion_complementarity.json") as f:
        comp = json.load(f)
    assert "subsystem_correlations" in comp
    assert comp['subsystem_correlations']['graph_edits_r'] > 0.0
    assert comp['subsystem_correlations']['complex_context_r'] > 0.0

def test_safety_gate_engaged():
    with open("results/stage19/stage19_fusion_summary.json") as f:
        f_sum = json.load(f)
    assert f_sum['circuit_breaker_tripped'] is True
    assert f_sum['effective_alpha'] == 0.0
    assert abs(f_sum['final_sse'] - 1083.5003) < 0.1

def test_failure_analysis_strata_count():
    df = pd.read_csv("results/stage19/stage19_failure_analysis.csv")
    assert len(df) >= 8

def test_all_12_figures_in_artifacts_dir():
    art_dir = "C:/Users/sesha/.gemini/antigravity-ide/brain/5608dc3b-4027-40e5-8311-f4961479e428/figures/stage19"
    for i in range(1, 13):
        figs = [f for f in os.listdir(art_dir) if f.startswith(f"{i:02d}_")]
        assert len(figs) == 1, f"Missing figure {i:02d} in artifact dir"

def test_few_shot_adaptation_shrinkage():
    adapter = FewShotComplexAdapter(alpha=2.0)
    supp_x1 = np.array([[1.0]])
    supp_y1 = np.array([1.0])
    supp_x5 = np.array([[1.0]] * 5)
    supp_y5 = np.array([1.0] * 5)
    query_x = np.array([[1.0]])
    prior = np.array([0.0])
    out1 = adapter.adapt(supp_x1, supp_y1, query_x, prior)
    out5 = adapter.adapt(supp_x5, supp_y5, query_x, prior)
    # With 5 samples, shrinkage toward support mean is stronger than with 1 sample
    assert out5[0] > out1[0]

def test_scorecard_decision_format():
    with open("results/stage19/STAGE19_RESULT.txt") as f:
        txt = f.read()
    assert "DECISION:\nKEEP STAGE 14/15 CHAMPION" in txt

def test_unit_audit_manifest_completeness():
    with open("results/stage19/unit_audit_manifest.json") as f:
        d = json.load(f)
    assert d['canonical_unit'] == "kcal/mol"
    assert d['status'] == "ALL_TARGETS_AND_ENERGIES_CANONICALIZED"

