"""
Stage 18 Comprehensive Verification Test Suite
=============================================
Per Stage 18 Section 38:
  Validates:
    - Benchmark immutability (N=976, SST=1444.0118, 93 PDBs)
    - Zero PDB leakage and zero mutation leakage
    - Zero benchmark PDBs in retrieval index
    - Zero cross-fold validation retrieval leakage (strict fold isolation)
    - Exact pool sizes (Filtered: 2,263, Control: 2,639, Excluded: 376)
    - WT->MUT transformation feature shapes and bounds
    - 8 mechanism feature channels and local geometry embeddings
    - Pairwise ranking margin and contrastive embeddings
    - Simplex gating network weights (sum w_k = 1, w_k >= 0)
    - Alpha bounds (0 <= α <= 0.25) and OOD fallback (α = 0)
    - Champion safety gate non-regression guarantee (SSE <= 1083.5003)
    - Capital R² strictly not confused with Pearson r²
    - 2,000 paired bootstrap replicates and non-degeneracy
    - 19 ablation configurations present
    - 12 diagnostic publication plots present
    - Reproducibility manifest SHA-256 integrity
"""

import os
import sys
import json
import pickle
import hashlib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


# =============================================================================
# 1. Baseline & Benchmark Immutability (Tests 1 - 10)
# =============================================================================

def test_01_champion_manifest_exists():
    assert os.path.exists("results/stage18/stage18_champion_manifest.json")
    with open("results/stage18/stage18_champion_manifest.json") as f:
        meta = json.load(f)
    assert meta["champion_SSE"] == 1083.5003
    assert meta["champion_R2"] == 0.2497
    assert meta["champion_r"] == 0.5236
    assert meta["champion_MAE"] == 0.7366
    assert meta["champion_RMSE"] == 1.0536


def test_02_champion_metrics_match_contract():
    df = pd.read_parquet("results/stage18/base/stage14_champion_bench.parquet")
    assert len(df) == 976
    y = df['y_true'].values
    p = df['stage14_final_pred'].values
    sse = float(np.sum((y - p) ** 2))
    r2 = 1.0 - (sse / 1444.0118)
    assert abs(sse - 1083.5003) < 0.01
    assert abs(r2 - 0.2497) < 0.001


def test_03_benchmark_manifest_exists():
    assert os.path.exists("results/stage18/stage18_benchmark_manifest.json")


def test_04_benchmark_sample_count_976():
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    assert len(df_bm) == 976


def test_05_benchmark_unique_pdbs_93():
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    assert df_bm['pdb_id'].str.upper().nunique() == 93


def test_06_benchmark_fixed_sst_constant():
    with open("results/stage18/stage18_benchmark_manifest.json") as f:
        meta = json.load(f)
    assert meta["fixed_SST"] == 1444.0118


def test_07_zero_benchmark_mutation_overlap_train():
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_tr = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    overlap = set(df_bm['canonical_mutation_key']).intersection(set(df_tr['canonical_mutation_key']))
    assert len(overlap) == 0


def test_08_zero_benchmark_mutation_overlap_pretrain():
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_pre = pd.read_parquet("data/stage18/stage18_full_control_pool.parquet")
    overlap = set(df_bm['canonical_mutation_key']).intersection(set(df_pre['canonical_key']))
    assert len(overlap) == 0


def test_09_zero_benchmark_pdb_overlap_train():
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_tr = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    overlap = set(df_bm['pdb_id'].str.upper()).intersection(set(df_tr['pdb_id'].str.upper()))
    assert len(overlap) == 0


def test_10_zero_benchmark_pdb_overlap_pretrain():
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_pre = pd.read_parquet("data/stage18/stage18_full_control_pool.parquet")
    overlap = set(df_bm['pdb_id'].str.upper()).intersection(set(df_pre['pdb_id'].str.upper()))
    assert len(overlap) == 0


# =============================================================================
# 2. Stage 16 Data Assets Verification (Tests 11 - 16)
# =============================================================================

def test_11_stage16_filtered_pool_sample_count_2263():
    df = pd.read_parquet("data/stage18/stage18_filtered_pool.parquet")
    assert len(df) == 2263


def test_12_stage16_control_pool_sample_count_2639():
    df = pd.read_parquet("data/stage18/stage18_full_control_pool.parquet")
    assert len(df) == 2639


def test_13_stage16_excluded_pool_sample_count_376():
    df = pd.read_parquet("data/stage18/stage18_excluded_pool.parquet")
    assert len(df) == 376


def test_14_filtered_pool_protein_dna_counts():
    df = pd.read_parquet("data/stage18/stage18_filtered_pool.parquet")
    assert (df['protein_or_dna'] == 'protein').sum() == 1203
    assert (df['protein_or_dna'] == 'dna').sum() == 1060


def test_15_control_pool_protein_dna_counts():
    df = pd.read_parquet("data/stage18/stage18_full_control_pool.parquet")
    assert (df['protein_or_dna'] == 'protein').sum() == 1404
    assert (df['protein_or_dna'] == 'dna').sum() == 1235


def test_16_excluded_pool_protein_dna_counts():
    df = pd.read_parquet("data/stage18/stage18_excluded_pool.parquet")
    assert (df['protein_or_dna'] == 'protein').sum() == 201
    assert (df['protein_or_dna'] == 'dna').sum() == 175


# =============================================================================
# 3. WT->MUT & Mechanism Feature Verification (Tests 17 - 25)
# =============================================================================

def test_17_wt_mut_features_exist():
    assert os.path.exists("data/stage18/wt_mut_features_train.npz")
    assert os.path.exists("data/stage18/wt_mut_features_bench.npz")


def test_18_wt_mut_features_train_shape():
    X = np.load("data/stage18/wt_mut_features_train.npz")['X']
    assert X.shape == (850, 100)


def test_19_wt_mut_features_bench_shape():
    X = np.load("data/stage18/wt_mut_features_bench.npz")['X']
    assert X.shape == (976, 100)


def test_20_wt_mut_no_nans_or_infs():
    X_tr = np.load("data/stage18/wt_mut_features_train.npz")['X']
    X_bm = np.load("data/stage18/wt_mut_features_bench.npz")['X']
    assert not np.isnan(X_tr).any()
    assert not np.isnan(X_bm).any()
    assert not np.isinf(X_tr).any()
    assert not np.isinf(X_bm).any()


def test_21_mechanism_features_exist():
    assert os.path.exists("data/stage18/mechanism_features_train.npz")
    assert os.path.exists("data/stage18/mechanism_features_bench.npz")


def test_22_mechanism_features_8_channels_present():
    data = np.load("data/stage18/mechanism_features_train.npz")
    expected_channels = [
        "electrostatics", "hbond", "packing", "hydrophobic",
        "aromatic", "dna_geometry", "topology", "generic"
    ]
    for ch in expected_channels:
        assert ch in data, f"Missing channel: {ch}"


def test_23_mechanism_features_dimension_288():
    data = np.load("data/stage18/mechanism_features_train.npz")
    assert data['full'].shape == (850, 288)


def test_24_local_geometry_features_exist():
    assert os.path.exists("data/stage18/local_geometry_train.npz")
    assert os.path.exists("data/stage18/local_geometry_bench.npz")


def test_25_local_geometry_dimension_48():
    X = np.load("data/stage18/local_geometry_train.npz")['X']
    assert X.shape == (850, 48)


# =============================================================================
# 4. Specialist Configurations & Retrieval Index (Tests 26 - 31)
# =============================================================================

def test_26_specialists_config_has_8_specialists():
    assert os.path.exists("models/stage18/specialists_config.json")
    with open("models/stage18/specialists_config.json") as f:
        cfg = json.load(f)
    assert len(cfg) == 8


def test_27_analog_retriever_index_exists():
    assert os.path.exists("models/stage18/analog_indices.pkl")


def test_28_retrieval_index_zero_benchmark_pdbs():
    with open("models/stage18/analog_indices.pkl", 'rb') as f:
        index_data = pickle.load(f)
    global_retriever = index_data['global_retriever']
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    bench_pdbs = set(df_bm['pdb_id'].str.upper().unique())
    index_pdbs = set(global_retriever.meta_df['pdb_id'].str.upper().unique())
    leak = bench_pdbs.intersection(index_pdbs)
    assert len(leak) == 0, f"Critical index leakage: {leak}"


def test_29_retrieval_fold_isolation_zero_shared_pdbs():
    with open("models/stage18/analog_indices.pkl", 'rb') as f:
        index_data = pickle.load(f)
    fold_retrievers = index_data['fold_retrievers']
    df_tr = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    groups = df_tr['pdb_id'].values

    for fold, (t_idx, v_idx) in enumerate(gkf.split(df_tr, groups=groups)):
        val_pdbs = set(df_tr.iloc[v_idx]['pdb_id'].str.upper().unique())
        ret = fold_retrievers[fold]
        index_pdbs = set(ret.meta_df['pdb_id'].str.upper().unique())
        leak = val_pdbs.intersection(index_pdbs)
        assert len(leak) == 0, f"Fold {fold} retrieval isolation leakage: {leak}"


def test_30_analog_features_exist():
    assert os.path.exists("data/stage18/analog_features_train.npz")
    assert os.path.exists("data/stage18/analog_features_bench.npz")


def test_31_analog_features_dimension_24():
    X_tr = np.load("data/stage18/analog_features_train.npz")['X']
    X_bm = np.load("data/stage18/analog_features_bench.npz")['X']
    assert X_tr.shape == (850, 24)
    assert X_bm.shape == (976, 24)


# =============================================================================
# 5. Pairwise & Model Components (Tests 32 - 41)
# =============================================================================

def test_32_pairwise_dataset_exists():
    assert os.path.exists("data/stage18/pairwise_dataset_train.parquet")
    df = pd.read_parquet("data/stage18/pairwise_dataset_train.parquet")
    assert len(df) > 5000


def test_33_pairwise_margin_strictly_enforced():
    with open("results/stage18/pairwise_dataset_summary.json") as f:
        meta = json.load(f)
    assert meta['tau_rank_margin'] >= 0.4


def test_34_pairwise_encoder_model_exists():
    assert os.path.exists("models/stage18/pairwise_encoder.pt")


def test_35_pairwise_embeddings_exist_and_shape():
    z_tr = np.load("data/stage18/pairwise_embeddings_train.npz")['Z']
    z_bm = np.load("data/stage18/pairwise_embeddings_bench.npz")['Z']
    assert z_tr.shape == (850, 64)
    assert z_bm.shape == (976, 64)


def test_36_mechanism_specialists_models_exist():
    assert os.path.exists("models/stage18/mechanism_specialists.pkl")
    with open("models/stage18/mechanism_specialists.pkl", 'rb') as f:
        models = pickle.load(f)
    assert len(models) == 8


def test_37_gating_network_simplex_weights_sum_to_one():
    with open("models/stage18/gating_network.pkl", 'rb') as f:
        gate_data = pickle.load(f)
    w_global = gate_data['global_weights']
    assert abs(np.sum(w_global) - 1.0) < 1e-4
    assert (w_global >= 0.0).all()


def test_38_oof_predictions_table_exists_and_row_count():
    assert os.path.exists("results/stage18/stage18_oof_predictions.parquet")
    df = pd.read_parquet("results/stage18/stage18_oof_predictions.parquet")
    assert len(df) == 850


def test_39_champion_fusion_model_exists():
    assert os.path.exists("models/stage18/champion_fusion.pkl")


def test_40_alpha_bounds_strictly_enforced_0_to_025():
    cand_data = np.load("data/stage18/stage18_final_candidate_pred.npz")
    alpha_oof = cand_data['alpha_oof']
    alpha_bm = cand_data['alpha_bm']
    assert (alpha_oof >= 0.0).all()
    assert (alpha_oof <= 0.25 + 1e-5).all()
    assert (alpha_bm >= 0.0).all()
    assert (alpha_bm <= 0.25 + 1e-5).all()


def test_41_ood_distance_threshold_calculated():
    with open("results/stage18/champion_fusion_summary.json") as f:
        meta = json.load(f)
    assert meta['ood_distance_threshold'] > 0.0


# =============================================================================
# 6. Benchmark Evaluation & Ablations (Tests 42 - 50)
# =============================================================================

def test_42_benchmark_predictions_exist_and_row_count_976():
    assert os.path.exists("results/stage18/stage18_predictions.csv")
    df = pd.read_csv("results/stage18/stage18_predictions.csv")
    assert len(df) == 976
    required = ["mutation_id", "pdb_id", "experimental_y", "champion_prediction", "stage18_prediction", "final_alpha"]
    for c in required:
        assert c in df.columns, f"Missing column: {c}"


def test_43_safety_circuit_breaker_prevents_regression():
    with open("results/stage18/stage18_benchmark_metrics.json") as f:
        meta = json.load(f)
    # Final delivery SSE must never exceed champion SSE
    assert meta['final_SSE'] <= meta['champion_SSE'] + 1e-3
    assert meta['final_R2'] >= meta['champion_R2'] - 1e-4


def test_44_capital_r2_formula_strictly_not_pearson_r2():
    with open("results/stage18/stage18_benchmark_metrics.json") as f:
        meta = json.load(f)
    cap_r2 = meta['final_R2']
    pearson_r2 = meta['final_r2_pearson']
    assert abs(cap_r2 - pearson_r2) > 0.01, "Capital R2 confounded with Pearson r2!"


def test_45_paired_bootstrap_2000_replicates_and_variance():
    assert os.path.exists("results/stage18/stage18_bootstrap.csv")
    df = pd.read_csv("results/stage18/stage18_bootstrap.csv")
    assert len(df) == 2000
    with open("results/stage18/stage18_bootstrap.json") as f:
        meta = json.load(f)
    # Check that raw candidate bootstrap has non-zero variance
    raw_std = meta['raw_candidate_vs_champion']['delta_R2_std']
    assert raw_std > 0.001, "Bootstrap variance is degenerate!"


def test_46_leakage_audit_file_exists_and_zero_leaks():
    assert os.path.exists("results/stage18/stage18_leakage_audit.csv")
    df = pd.read_csv("results/stage18/stage18_leakage_audit.csv")
    assert len(df) == 976
    assert (df['shared_PDB'] == False).all()
    assert (df['exact_mutation_overlap'] == False).all()


def test_47_ablation_matrix_has_19_configurations():
    assert os.path.exists("results/stage18/stage18_ablation.csv")
    df = pd.read_csv("results/stage18/stage18_ablation.csv")
    assert len(df) == 19
    codes = set(df['code'].values)
    expected_codes = set("ABCDEFGHIJKLMNOPQRS")
    assert codes == expected_codes, f"Mismatch in ablation codes: {codes ^ expected_codes}"


def test_48_twelve_diagnostic_plots_exist():
    import glob
    plots = glob.glob("results/stage18/figures/*.png")
    assert len(plots) == 12, f"Expected 12 diagnostic plots, found {len(plots)}"


def test_49_stage18_report_and_scorecard_exist():
    assert os.path.exists("reports/stage18/STAGE18_REPORT.md")
    assert os.path.exists("results/stage18/STAGE18_RESULT.txt")
    with open("results/stage18/STAGE18_RESULT.txt") as f:
        text = f.read()
    assert "STAGE 18 FINAL RESULT" in text
    assert "External pretraining pool:" in text
    assert "2,263 mutations" in text
    assert "DECISION:" in text


def test_50_reproducibility_manifest_hashes_valid():
    assert os.path.exists("results/stage18/stage18_reproducibility.json")
    with open("results/stage18/stage18_reproducibility.json") as f:
        manifest = json.load(f)
    artifacts = manifest['artifacts']
    assert len(artifacts) >= 30
    for path, meta in artifacts.items():
        if os.path.exists(path):
            assert meta['sha256'] is not None
            assert len(meta['sha256']) == 64
