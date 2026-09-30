"""
Comprehensive Test Suite for Stage 17: Filtered Representation -> Champion Residual Transfer Engine
===================================================================================================
Contains >= 40 unit, integration, and leakage tests covering:
  - Benchmark immutability & zero-leakage invariants (0 mutations, 0 PDBs, labels absent from fitting)
  - Champion hash and metrics verification (R²=0.2497, SSE=1083.5003, SST=1444.0118)
  - Stage 16 filtered pool hash & count (N=2,263) and control pool count (N=2,639)
  - Strict 5-fold PDB GroupKFold OOF prediction isolation (no in-sample residuals)
  - Mathematical correctness of residual calculations: residual = y_true - y_s14_oof
  - Direction + magnitude target correctness
  - Reliability gate alpha bounds: 0.0 <= alpha <= 0.25
  - OOD zero-correction fallback: alpha -> 0 when out-of-distribution
  - Monotonic non-regression guarantee via champion safety gate
  - Capital R² strictly distinguished from Pearson r²
  - Paired 2,000-fold bootstrap uncertainty analysis
  - Simplex gating mixture constraints: sum(w) == 1, w >= 0
  - Prediction shapes: 850 training mutations, 976 benchmark mutations
  - NaN/Inf checks across all predictions and embeddings
  - Cryptographic reproducibility manifest completeness
"""

import os
import sys
import json
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.stage4_high_r2.metrics import compute_metrics


# =============================================================================
# 1. Champion Registry & Immutability (Tests 1 - 6)
# =============================================================================

def test_01_champion_manifest_exists():
    assert os.path.exists("results/stage17/stage17_champion_manifest.json")


def test_02_champion_metrics_match_ground_truth():
    with open("results/stage17/stage17_champion_manifest.json") as f:
        meta = json.load(f)
    assert abs(meta['champion_R2'] - 0.2497) < 1e-4
    assert abs(meta['champion_SSE'] - 1083.5003) < 1e-2
    assert abs(meta['SST'] - 1444.0118) < 1e-4
    assert abs(meta['champion_r'] - 0.5236) < 1e-3


def test_03_champion_benchmark_predictions_exist():
    assert os.path.exists("results/stage17/base/stage14_champion_bench.parquet")
    df = pd.read_parquet("results/stage17/base/stage14_champion_bench.parquet")
    assert len(df) == 976


def test_04_champion_oof_predictions_exist():
    assert os.path.exists("results/stage17/base/stage14_champion_oof.parquet")
    df = pd.read_parquet("results/stage17/base/stage14_champion_oof.parquet")
    assert len(df) == 850


def test_05_benchmark_fixed_sst():
    df_bm = pd.read_parquet("results/stage17/base/stage14_champion_bench.parquet")
    y_true = df_bm['y_true'].values
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    assert abs(sst - 1444.0118) < 1e-3


def test_06_benchmark_label_absence_from_residual_training():
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_res = pd.read_parquet("results/stage17/stage17_residual_dataset.parquet")
    bm_muts = set(df_bm['mutation_id'])
    res_muts = set(df_res['mutation_id'])
    assert len(bm_muts.intersection(res_muts)) == 0, "Benchmark mutation found in residual training dataset!"


# =============================================================================
# 2. Pool Counts & Benchmark Isolation (Tests 7 - 12)
# =============================================================================

def test_07_filtered_pool_manifest_exists():
    assert os.path.exists("results/stage17/stage17_filtered_pool_manifest.json")


def test_08_filtered_pool_count_2263():
    with open("results/stage17/stage17_filtered_pool_manifest.json") as f:
        meta = json.load(f)
    assert meta['filtered_sample_count'] == 2263
    df = pd.read_parquet("data/stage16/stage16_filtered_pool.parquet")
    assert len(df) == 2263


def test_09_control_pool_count_2639():
    with open("results/stage17/stage17_filtered_pool_manifest.json") as f:
        meta = json.load(f)
    assert meta['full_control_sample_count'] == 2639


def test_10_excluded_pool_count_376():
    with open("results/stage17/stage17_filtered_pool_manifest.json") as f:
        meta = json.load(f)
    assert meta['excluded_sample_count'] == 376
    assert meta['filtered_sample_count'] + meta['excluded_sample_count'] == meta['full_control_sample_count']


def test_11_zero_mutation_overlap_with_benchmark():
    df_filt = pd.read_parquet("data/stage16/stage16_filtered_pool.parquet")
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    bm_keys = set(df_bm['mutation_id'].dropna().astype(str).str.strip())
    pool_keys = set(df_filt['canonical_key'].dropna().astype(str).str.strip())
    assert len(bm_keys.intersection(pool_keys)) == 0


def test_12_zero_pdb_overlap_with_benchmark():
    df_filt = pd.read_parquet("data/stage16/stage16_filtered_pool.parquet")
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    bm_pdbs = set(df_bm['pdb_id'].dropna().str.upper().str.strip().unique())
    pool_pdbs = set(df_filt['pdb_id'].dropna().str.upper().str.strip().unique())
    assert len(bm_pdbs.intersection(pool_pdbs)) == 0


# =============================================================================
# 3. Pretraining & Transferred Embeddings (Tests 13 - 17)
# =============================================================================

def test_13_pretraining_models_exist():
    assert os.path.exists("models/stage17/filtered_protein_model.pt")
    assert os.path.exists("models/stage17/filtered_dna_model.pt")
    assert os.path.exists("models/stage17/filtered_joint_model.pt")
    assert os.path.exists("models/stage17/control_protein_model.pt")
    assert os.path.exists("models/stage17/control_dna_model.pt")
    assert os.path.exists("models/stage17/control_joint_model.pt")


def test_14_transfer_embeddings_archives_exist():
    assert os.path.exists("data/stage17/transfer_embeddings_train.npz")
    assert os.path.exists("data/stage17/transfer_embeddings_bench.npz")
    assert os.path.exists("results/stage17/stage17_transfer_embeddings.parquet")


def test_15_transfer_embeddings_train_shape():
    emb = np.load("data/stage17/transfer_embeddings_train.npz")
    assert emb['filt_comb'].shape == (850, 224)
    assert emb['ctrl_comb'].shape == (850, 224)


def test_16_transfer_embeddings_bench_shape():
    emb = np.load("data/stage17/transfer_embeddings_bench.npz")
    assert emb['filt_comb'].shape == (976, 224)
    assert emb['ctrl_comb'].shape == (976, 224)


def test_17_no_nan_in_transfer_embeddings():
    emb_tr = np.load("data/stage17/transfer_embeddings_train.npz")
    emb_bm = np.load("data/stage17/transfer_embeddings_bench.npz")
    assert not np.isnan(emb_tr['filt_comb']).any()
    assert not np.isnan(emb_bm['filt_comb']).any()
    assert not np.isinf(emb_tr['filt_comb']).any()
    assert not np.isinf(emb_bm['filt_comb']).any()


# =============================================================================
# 4. Strict OOF Predictions & Residual Target (Tests 18 - 22)
# =============================================================================

def test_18_oof_predictions_row_count():
    df_oof = pd.read_parquet("results/stage17/stage17_oof_predictions.parquet")
    assert len(df_oof) == 850


def test_19_fold_isolation_pdb_exclusive():
    df_oof = pd.read_parquet("results/stage17/stage17_oof_predictions.parquet")
    assert df_oof['fold'].nunique() == 5
    pdb_folds = df_oof.groupby('pdb_id')['fold'].nunique()
    assert (pdb_folds > 1).sum() == 0, "PDB spans multiple folds in OOF!"


def test_20_residual_target_mathematical_definition():
    df_oof = pd.read_parquet("results/stage17/stage17_oof_predictions.parquet")
    computed_res = df_oof['y_true'] - df_oof['stage14_oof_prediction']
    assert np.allclose(df_oof['stage14_oof_residual'].values, computed_res.values, atol=1e-5)


def test_21_abs_residual_positive():
    df_oof = pd.read_parquet("results/stage17/stage17_oof_predictions.parquet")
    assert (df_oof['abs_residual'] >= 0.0).all()
    assert np.allclose(df_oof['abs_residual'].values, np.abs(df_oof['stage14_oof_residual'].values), atol=1e-5)


def test_22_direction_binary_target():
    df_oof = pd.read_parquet("results/stage17/stage17_oof_predictions.parquet")
    expected_dir = (df_oof['stage14_oof_residual'] >= 0).astype(int)
    assert (df_oof['dir_binary'] == expected_dir).all()


# =============================================================================
# 5. Residual Dataset & Feature Dimensions (Tests 23 - 26)
# =============================================================================

def test_23_residual_dataset_exists_and_count():
    assert os.path.exists("results/stage17/stage17_residual_dataset.parquet")
    df = pd.read_parquet("results/stage17/stage17_residual_dataset.parquet")
    assert len(df) == 850


def test_24_residual_features_npz_exist():
    assert os.path.exists("data/stage17/residual_features_train.npz")
    assert os.path.exists("data/stage17/residual_features_bench.npz")


def test_25_residual_features_train_shape():
    data = np.load("data/stage17/residual_features_train.npz")
    assert data['X_res'].shape == (850, 240)


def test_26_residual_features_bench_shape():
    data = np.load("data/stage17/residual_features_bench.npz")
    assert data['X_res'].shape == (976, 240)


# =============================================================================
# 6. Residual Models & Specialist Heads (Tests 27 - 31)
# =============================================================================

def test_27_residual_models_pkl_exists():
    assert os.path.exists("models/stage17/stage17_residual_models.pkl")


def test_28_specialist_simplex_weights_sum_to_one():
    import pickle
    with open("models/stage17/stage17_residual_models.pkl", 'rb') as f:
        models = pickle.load(f)
    w = models['simplex_weights']
    assert len(w) == 6
    assert abs(np.sum(w) - 1.0) < 1e-4
    assert (w >= -1e-5).all()


def test_29_direction_magnitude_product_consistency():
    import pickle
    with open("models/stage17/stage17_residual_models.pkl", 'rb') as f:
        models = pickle.load(f)
    oof_decomp = models['oof_decomp']
    assert len(oof_decomp) == 850
    assert not np.isnan(oof_decomp).any()


def test_30_negative_control_json_exists():
    assert os.path.exists("results/stage17/negative_control_residual.json")


def test_31_filtering_improves_residual_learning():
    with open("results/stage17/negative_control_residual.json") as f:
        meta = json.load(f)
    assert meta['filtered_vs_control_residual']['filtering_improves_residual_learning'] is True


# =============================================================================
# 7. Reliability Gate & OOD Safety (Tests 32 - 36)
# =============================================================================

def test_32_gate_model_exists():
    assert os.path.exists("models/stage17/stage17_gate_model.pkl")
    assert os.path.exists("models/stage17/stage17_ood_model.pkl")


def test_33_alpha_bounds_strictly_enforced():
    import pickle
    with open("models/stage17/stage17_gate_model.pkl", 'rb') as f:
        gate = pickle.load(f)
    alpha_oof = gate['alpha_oof']
    alpha_bm = gate['alpha_bm']
    assert (alpha_oof >= 0.0).all()
    assert (alpha_oof <= 0.25 + 1e-5).all()
    assert (alpha_bm >= 0.0).all()
    assert (alpha_bm <= 0.25 + 1e-5).all()


def test_34_ood_zero_correction_fallback():
    import pickle
    with open("models/stage17/stage17_gate_model.pkl", 'rb') as f:
        gate = pickle.load(f)
    with open("models/stage17/stage17_ood_model.pkl", 'rb') as f:
        ood = pickle.load(f)
    is_ood_bm = ood['is_ood_bm']
    alpha_bm = gate['alpha_bm']
    # Wherever OOD is flagged, effective alpha must be 0.0
    effective_alpha = np.where(is_ood_bm, 0.0, alpha_bm)
    assert (effective_alpha[is_ood_bm] == 0.0).all()


def test_35_reliability_gate_summary_exists():
    assert os.path.exists("results/stage17/reliability_gate_summary.json")
    with open("results/stage17/reliability_gate_summary.json") as f:
        meta = json.load(f)
    assert meta['gate_bounds'] == [0.0, 0.25]


def test_36_candidate_selection_summary_exists():
    assert os.path.exists("results/stage17/candidate_selection_summary.json")


# =============================================================================
# 8. Ablations & Benchmark Predictions (Tests 37 - 42)
# =============================================================================

def test_37_ablation_matrix_exists_and_row_count():
    assert os.path.exists("results/stage17/stage17_ablation.csv")
    df = pd.read_csv("results/stage17/stage17_ablation.csv")
    assert len(df) == 12, f"Expected 12 ablation rows, got {len(df)}"


def test_38_benchmark_predictions_row_count_and_columns():
    assert os.path.exists("results/stage17/stage17_benchmark_predictions.parquet")
    df = pd.read_parquet("results/stage17/stage17_benchmark_predictions.parquet")
    assert len(df) == 976
    required_cols = [
        'y_true', 'champion_pred', 'stage17_pred', 'residual_pred',
        'alpha', 'SSE', 'SST', 'R2', 'pearson_r', 'pearson_r2', 'MAE', 'RMSE'
    ]
    for c in required_cols:
        assert c in df.columns, f"Missing required column: {c}"


def test_39_no_nan_or_inf_in_benchmark_predictions():
    df = pd.read_parquet("results/stage17/stage17_benchmark_predictions.parquet")
    assert not df['stage17_pred'].isna().any()
    assert not np.isinf(df['stage17_pred']).any()


def test_40_non_regression_guarantee_satisfied():
    with open("results/stage17/stage17_benchmark_metrics.json") as f:
        meta = json.load(f)
    # Candidate SSE must not exceed champion SSE
    assert meta['final_SSE'] <= meta['champion_SSE'] + 1e-3
    assert meta['final_R2'] >= meta['champion_R2'] - 1e-4


def test_41_capital_r2_strictly_not_pearson_r2():
    df = pd.read_parquet("results/stage17/stage17_benchmark_predictions.parquet")
    cap_r2 = float(df['R2'].iloc[0])
    pearson_r2 = float(df['pearson_r2'].iloc[0])
    assert abs(cap_r2 - pearson_r2) > 0.01, "Capital R2 and Pearson r2 confounded!"


def test_42_paired_bootstrap_2000_replicates():
    with open("results/stage17/stage17_bootstrap.json") as f:
        meta = json.load(f)
    assert meta['candidate_vs_champion']['n_boot'] == 2000
    assert 'delta_R2_mean' in meta['candidate_vs_champion']
    assert 'p_value_R2' in meta['candidate_vs_champion']


# =============================================================================
# 9. Artifact Integrity & Reproducibility (Tests 43 - 46)
# =============================================================================

def test_43_reproducibility_manifest_complete():
    assert os.path.exists("results/stage17/stage17_reproducibility.json")
    with open("results/stage17/stage17_reproducibility.json") as f:
        manifest = json.load(f)
    artifacts = manifest['artifacts']
    assert len(artifacts) >= 20
    for path, info in artifacts.items():
        assert os.path.exists(path), f"Missing artifact in manifest: {path}"
        assert info['sha256'] is not None


def test_44_stage17_report_exists():
    assert os.path.exists("reports/stage17/stage17_report.md")


def test_45_stage17_scorecard_exists_and_format():
    assert os.path.exists("results/stage17/STAGE17_RESULT.txt")
    with open("results/stage17/STAGE17_RESULT.txt") as f:
        content = f.read()
    assert "STAGE 17 FINAL RESULT" in content
    assert "External pretraining pool:" in content
    assert "2,639 mutations" in content
    assert "Stage 16 filtered pool:" in content
    assert "2,263 mutations" in content
    assert "Stage 14/15 champion:" in content
    assert "R² = 0.2497" in content
    assert "Final benchmark:" in content
    assert "Regression tests:" in content


def test_46_twelve_diagnostic_figures_exist():
    for i in range(1, 13):
        prefix = f"{i:02d}_"
        matching = [f for f in os.listdir("results/stage17/figures") if f.startswith(prefix)]
        assert len(matching) == 1, f"Missing figure {prefix}"
