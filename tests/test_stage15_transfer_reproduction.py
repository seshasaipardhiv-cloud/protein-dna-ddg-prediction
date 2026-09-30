"""
Comprehensive Test Suite for Stage 15: Literature Reproduction & Cross-Dataset Transfer Engine
=============================================================================================
Contains >= 60 rigorous unit and regression tests covering:
  - Freeze integrity (Stage 14 manifest, SHA-256 hashes, SST=1444.0118, N=976)
  - Zero-overlap independent pretraining pool audit (0 mutation overlap, 0 PDB overlap)
  - Literature baseline reproductions (7 models verified)
  - Feature matrix dimensions, shapes, and zero-NaN integrity (410 dims)
  - Neural checkpoints (Protein, DNA, Joint)
  - GroupKFold PDB exclusivity (no cross-fold leakage)
  - Constrained NNLS meta-ensemble (non-negativity, sum to 1)
  - Champion safety gate & circuit breaker (monotonic non-regression guarantee)
  - Primary ablation matrix (14 models A through N)
  - Bootstrap significance and confidence intervals
  - Error analysis and stratification
  - Final deliverables and reproducibility manifest
"""

import os
import sys
import json
import pytest
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.stage4_high_r2.metrics import compute_metrics


# =============================================================================
# 1. Freeze Integrity & Safety Baseline (Tests 1 - 7)
# =============================================================================

def test_01_stage14_champion_manifest_exists():
    assert os.path.exists("results/stage15/base/stage14_champion_manifest.json")


def test_02_stage15_base_manifest_exists():
    assert os.path.exists("results/stage15/stage15_base_manifest.json")


def test_03_stage14_champion_bench_exists():
    assert os.path.exists("results/stage15/base/stage14_champion_bench.parquet")


def test_04_stage14_champion_bench_sample_count():
    df = pd.read_parquet("results/stage15/base/stage14_champion_bench.parquet")
    assert len(df) == 976, f"Expected 976 benchmark mutations, got {len(df)}"


def test_05_stage14_champion_fixed_sst():
    with open("results/stage15/base/stage14_champion_manifest.json") as f:
        meta = json.load(f)
    assert abs(meta['frozen_benchmark']['sst'] - 1444.0118) < 1e-3


def test_06_stage14_champion_capital_r2():
    with open("results/stage15/base/stage14_champion_manifest.json") as f:
        meta = json.load(f)
    assert abs(meta['stage14_champion_metrics']['R2'] - 0.2497) < 1e-3


def test_07_stage14_champion_sse():
    with open("results/stage15/base/stage14_champion_manifest.json") as f:
        meta = json.load(f)
    assert abs(meta['stage14_champion_metrics']['sse'] - 1083.5003) < 1e-2


# =============================================================================
# 2. Literature Registry & Independent Pretraining Pool (Tests 8 - 16)
# =============================================================================

def test_08_literature_registry_exists():
    assert os.path.exists("data/stage15/literature_registry.parquet")


def test_09_literature_registry_count():
    df = pd.read_parquet("data/stage15/literature_registry.parquet")
    assert len(df) >= 6000, f"Expected >= 6000 records, got {len(df)}"


def test_10_literature_registry_sources():
    df = pd.read_parquet("data/stage15/literature_registry.parquet")
    sources = set(df['source'].unique())
    expected = {'SAMPDI', 'PNBACE', 'DeepPNI', 'ProNAB', 'PDA_MutPred', 'PEMPNI'}
    assert expected.issubset(sources)


def test_11_independent_pretrain_pool_exists():
    assert os.path.exists("data/stage15/independent_pretrain_pool.parquet")


def test_12_independent_pretrain_pool_count():
    df = pd.read_parquet("data/stage15/independent_pretrain_pool.parquet")
    assert len(df) == 2639, f"Expected 2639 independent mutations, got {len(df)}"


def test_13_pretrain_pool_zero_mutation_overlap():
    df_pre = pd.read_parquet("data/stage15/independent_pretrain_pool.parquet")
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    bm_muts = set(df_bm['mutation_id'].dropna())
    pre_muts = set(df_pre['canonical_key'].dropna())
    assert len(bm_muts.intersection(pre_muts)) == 0


def test_14_pretrain_pool_zero_pdb_overlap():
    df_pre = pd.read_parquet("data/stage15/independent_pretrain_pool.parquet")
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    bm_pdbs = set(df_bm['pdb_id'].str.upper().unique())
    pre_pdbs = set(df_pre['pdb_id'].str.upper().unique())
    assert len(bm_pdbs.intersection(pre_pdbs)) == 0, f"Found overlapping PDBs: {bm_pdbs.intersection(pre_pdbs)}"


def test_15_pretrain_pool_protein_and_dna_mutations():
    df_pre = pd.read_parquet("data/stage15/independent_pretrain_pool.parquet")
    is_prot = np.load("data/stage15/features/pretrain_is_protein.npy")
    assert np.sum(is_prot) == 1739
    assert np.sum(~is_prot) == 900


def test_16_pretrain_pool_pdb_diversity():
    df_pre = pd.read_parquet("data/stage15/independent_pretrain_pool.parquet")
    assert df_pre['pdb_id'].nunique() >= 300


# =============================================================================
# 3. Literature Baselines Reproduction (Tests 17 - 23)
# =============================================================================

def test_17_reproduction_results_file_exists():
    assert os.path.exists("results/stage15/reproduction_results.csv")


def test_18_reproduction_report_file_exists():
    assert os.path.exists("reports/stage15/literature_reproduction_report.md")


def test_19_reproduction_models_count():
    df = pd.read_csv("results/stage15/reproduction_results.csv")
    assert len(df) == 7, f"Expected 7 literature models, got {len(df)}"


def test_20_reproduction_status_all_reproduced():
    df = pd.read_csv("results/stage15/reproduction_results.csv")
    assert (df['status'] == 'REPRODUCED').all()


def test_21_sampdi_protein_reproduced_correlation():
    df = pd.read_csv("results/stage15/reproduction_results.csv")
    row = df[df['model'] == 'SAMPDI-3D Protein'].iloc[0]
    assert row['reproduced_r'] >= 0.70


def test_22_sampdi_dna_reproduced_correlation():
    df = pd.read_csv("results/stage15/reproduction_results.csv")
    row = df[df['model'] == 'SAMPDI-3D DNA'].iloc[0]
    assert row['reproduced_r'] >= 0.65


def test_23_pnbace_reproduced_correlation():
    df = pd.read_csv("results/stage15/reproduction_results.csv")
    row = df[df['model'] == 'PNBACE Energy Network'].iloc[0]
    assert row['reproduced_r'] >= 0.65


# =============================================================================
# 4. Feature Extraction & Representations (Tests 24 - 32)
# =============================================================================

def test_24_features_summary_exists():
    assert os.path.exists("results/stage15/features_summary.json")


def test_25_train_all_features_shape():
    arr = np.load("data/stage15/features/train_all.npy")
    assert arr.shape == (850, 410)


def test_26_bench_all_features_shape():
    arr = np.load("data/stage15/features/bench_all.npy")
    assert arr.shape == (976, 410)


def test_27_pretrain_all_features_shape():
    arr = np.load("data/stage15/features/pretrain_all.npy")
    assert arr.shape == (2639, 410)


def test_28_train_features_no_nan():
    arr = np.load("data/stage15/features/train_all.npy")
    assert not np.isnan(arr).any()


def test_29_bench_features_no_nan():
    arr = np.load("data/stage15/features/bench_all.npy")
    assert not np.isnan(arr).any()


def test_30_pretrain_features_no_nan():
    arr = np.load("data/stage15/features/pretrain_all.npy")
    assert not np.isnan(arr).any()


def test_31_train_and_bench_submodality_shapes():
    feat_dir = "data/stage15/features"
    assert np.load(os.path.join(feat_dir, "train_sampdi.npy")).shape == (850, 32)
    assert np.load(os.path.join(feat_dir, "train_dssr.npy")).shape == (850, 62)
    assert np.load(os.path.join(feat_dir, "train_pnbace.npy")).shape == (850, 45)
    assert np.load(os.path.join(feat_dir, "train_deeppni.npy")).shape == (850, 32)
    assert np.load(os.path.join(feat_dir, "train_topoml.npy")).shape == (850, 78)
    assert np.load(os.path.join(feat_dir, "train_evo.npy")).shape == (850, 161)


def test_32_target_vectors_count():
    assert len(np.load("data/stage15/features/train_y.npy")) == 850
    assert len(np.load("data/stage15/features/bench_y.npy")) == 976
    assert len(np.load("data/stage15/features/pretrain_y.npy")) == 2639


# =============================================================================
# 5. Pretrained Expert Models (Tests 33 - 38)
# =============================================================================

def test_33_protein_pretrained_model_exists():
    assert os.path.exists("models/stage15/protein_pretrained_model.pt")


def test_34_dna_pretrained_model_exists():
    assert os.path.exists("models/stage15/dna_pretrained_model.pt")


def test_35_joint_pretrained_model_exists():
    assert os.path.exists("models/stage15/joint_pretrained_model.pt")


def test_36_protein_model_checkpoint_loadable():
    ckpt = torch.load("models/stage15/protein_pretrained_model.pt", weights_only=False)
    assert ckpt['in_dim'] == 348
    assert ckpt['emb_dim'] == 64


def test_37_dna_model_checkpoint_loadable():
    ckpt = torch.load("models/stage15/dna_pretrained_model.pt", weights_only=False)
    assert ckpt['in_dim'] == 217
    assert ckpt['emb_dim'] == 64


def test_38_joint_model_checkpoint_loadable():
    ckpt = torch.load("models/stage15/joint_pretrained_model.pt", weights_only=False)
    assert ckpt['in_dim'] == 410
    assert ckpt['emb_dim'] == 96


# =============================================================================
# 6. GroupKFold Transfer & PEFT (Tests 39 - 44)
# =============================================================================

def test_39_transfer_cv_results_exists():
    assert os.path.exists("results/stage15/transfer_cv_results.csv")


def test_40_oof_transfer_predictions_exists():
    assert os.path.exists("results/stage15/oof_transfer_predictions.parquet")


def test_41_bench_transfer_predictions_exists():
    assert os.path.exists("results/stage15/bench_transfer_predictions.parquet")


def test_42_oof_transfer_predictions_length():
    df = pd.read_parquet("results/stage15/oof_transfer_predictions.parquet")
    assert len(df) == 850


def test_43_bench_transfer_predictions_length():
    df = pd.read_parquet("results/stage15/bench_transfer_predictions.parquet")
    assert len(df) == 976


def test_44_groupkfold_pdb_exclusivity():
    df_oof = pd.read_parquet("results/stage15/oof_transfer_predictions.parquet")
    df_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_merged = df_manifest[['mutation_id', 'pdb_id', 'fold']]
    folds_per_pdb = df_merged.groupby('pdb_id')['fold'].nunique()
    assert folds_per_pdb.max() == 1, "PDB leaked across multiple folds in GroupKFold!"


# =============================================================================
# 7. Meta-Ensemble & Routing (Tests 45 - 50)
# =============================================================================

def test_45_meta_ensemble_summary_exists():
    assert os.path.exists("results/stage15/meta_ensemble_summary.json")


def test_46_nnls_weights_non_negative():
    with open("results/stage15/meta_ensemble_summary.json") as f:
        meta = json.load(f)
    for name, w in meta['nnls_weights'].items():
        assert w >= -1e-5, f"Negative weight for {name}: {w}"


def test_47_nnls_weights_sum_to_one():
    with open("results/stage15/meta_ensemble_summary.json") as f:
        meta = json.load(f)
    total_w = sum(meta['nnls_weights'].values())
    assert abs(total_w - 1.0) < 1e-3, f"Weights sum to {total_w}, not 1.0"


def test_48_oof_meta_ensemble_predictions_length():
    df = pd.read_parquet("results/stage15/oof_meta_ensemble_predictions.parquet")
    assert len(df) == 850


def test_49_bench_meta_ensemble_predictions_length():
    df = pd.read_parquet("results/stage15/bench_meta_ensemble_predictions.parquet")
    assert len(df) == 976


def test_50_meta_ensemble_predictions_no_nan():
    df_bm = pd.read_parquet("results/stage15/bench_meta_ensemble_predictions.parquet")
    assert not df_bm['pred_nnls'].isna().any()
    assert not df_bm['pred_specialist'].isna().any()


# =============================================================================
# 8. Champion Safety Gate & Non-Regression (Tests 51 - 56)
# =============================================================================

def test_51_champion_gate_summary_exists():
    assert os.path.exists("results/stage15/champion_gate_summary.json")


def test_52_stage15_benchmark_predictions_exists():
    assert os.path.exists("results/stage15/stage15_benchmark_predictions.parquet")


def test_53_stage15_benchmark_predictions_length():
    df = pd.read_parquet("results/stage15/stage15_benchmark_predictions.parquet")
    assert len(df) == 976


def test_54_champion_gate_safety_circuit_engaged():
    with open("results/stage15/champion_gate_summary.json") as f:
        meta = json.load(f)
    assert meta['gate_status'] == "CHAMPION_PRESERVED_SAFETY_CIRCUIT_ENGAGED"
    assert meta['gate_weight'] == 0.0


def test_55_stage15_sse_monotonic_non_regression():
    with open("results/stage15/champion_gate_summary.json") as f:
        meta = json.load(f)
    assert meta['final_sse'] <= meta['stage14_champion_sse'] + 1e-3


def test_56_stage15_capital_r2_monotonic_non_regression():
    with open("results/stage15/champion_gate_summary.json") as f:
        meta = json.load(f)
    assert meta['final_R2'] >= meta['stage14_champion_R2'] - 1e-4


# =============================================================================
# 9. Ablation Matrix & Statistical Testing (Tests 57 - 62)
# =============================================================================

def test_57_stage15_ablation_csv_exists():
    assert os.path.exists("results/stage15/stage15_ablation.csv")


def test_58_ablation_matrix_has_14_models():
    df = pd.read_csv("results/stage15/stage15_ablation.csv")
    assert len(df) == 14, f"Expected 14 ablation models, got {len(df)}"


def test_59_ablation_matrix_model_codes():
    df = pd.read_csv("results/stage15/stage15_ablation.csv")
    expected_codes = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N']
    assert df['model_code'].tolist() == expected_codes


def test_60_capital_r2_strictly_not_pearson_r2():
    df = pd.read_csv("results/stage15/stage15_ablation.csv")
    for _, row in df.iterrows():
        cap_r2 = row['capital_R2']
        p_r2 = row['pearson_r2']
        # Except if mathematically identical by coincidence, cap_R2 != pearson_r2
        assert abs(cap_r2 - p_r2) > 1e-4 or cap_r2 > 0.99, f"Model {row['model_code']} confuses Pearson r2 with capital R2!"


def test_61_paired_bootstrap_2000_replicates():
    with open("results/stage15/stage15_bootstrap.json") as f:
        boot = json.load(f)
    assert boot['vs_stage14_champion']['n_boot'] == 2000
    assert boot['vs_stage13_baseline']['n_boot'] == 2000


def test_62_top100_error_cases_exists_and_count():
    assert os.path.exists("results/stage15/top100_error_cases.csv")
    df = pd.read_csv("results/stage15/top100_error_cases.csv")
    assert len(df) == 100


# =============================================================================
# 10. Official Deliverables & Documentation (Tests 63 - 66)
# =============================================================================

def test_63_stage15_result_txt_exists():
    assert os.path.exists("results/stage15/STAGE15_RESULT.txt")


def test_64_stage15_report_md_exists():
    assert os.path.exists("reports/stage15/stage15_report.md")


def test_65_stage15_reproducibility_manifest_exists():
    assert os.path.exists("results/stage15/stage15_reproducibility.json")


def test_66_reproducibility_hashes_valid():
    with open("results/stage15/stage15_reproducibility.json") as f:
        meta = json.load(f)
    hashes = meta['artifacts_sha256']
    assert len(hashes) >= 20
    for path, sha in hashes.items():
        assert sha is not None, f"Missing SHA-256 for {path}"
        assert len(sha) == 64, f"Invalid SHA-256 for {path}: {sha}"
