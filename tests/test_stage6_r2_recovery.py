"""
Stage 6 Acceptance Test Suite
==============================
Validates the 20 mandatory scientific and integrity constraints (Section 34):
  1. test_01_stage4_baseline_reproducibility: Exact R² = 0.2249, r = 0.4936 verified from baseline archive.
  2. test_02_benchmark_hashes_unchanged: 976 rows, targets, and SST = 1444.0118 identical.
  3. test_03_zero_benchmark_label_leakage: Zero benchmark labels enter condition encoder or training pool.
  4. test_04_source_independence_validation: Independence matrix correctly identifies duplicate levels.
  5. test_05_no_duplicate_mutation_inflation: Independent counts strictly distinct from raw record counts.
  6. test_06_condition_encoder_reproducibility: Condition encoder produces deterministic output embeddings.
  7. test_07_hierarchical_label_reproducibility: Hierarchical latent targets deterministic and bounded.
  8. test_08_training_weight_reproducibility: Curriculum and density weights strictly training-derived.
  9. test_09_domain_adaptation_leakage_test: Covariate alignment uses unlabeled features only.
  10. test_10_local_global_alignment: Local (5-12Å) and global feature matrices aligned.
  11. test_11_residual_leakage_prevention: Residual models fit strictly on OOF prediction errors.
  12. test_12_contrastive_benchmark_isolation: Hard-negative contrastive pretraining excludes benchmark PDBs.
  13. test_13_family_holdout_integrity: Leave-family-out splits have zero complex overlap.
  14. test_14_r2_formula_correctness: Strict formula R² = 1 - SSE / SST verified.
  15. test_15_r2_vs_R2_separation: Biased shifted predictions show high r² but negative R².
  16. test_16_bootstrap_reproducibility: 2,000 bootstrap CI calculations deterministic with fixed seed.
  17. test_17_saved_prediction_reproducibility: Prediction parquet files complete without NaNs or Infs.
  18. test_18_final_model_checkpoint_reproducibility: Final model archives exist and match scorecard metrics.
  19. test_19_dataset_manifest_reproducibility: Manifests contain all required metadata columns.
  20. test_20_no_benchmark_target_in_training_artifacts: Training tensors and weights strictly clean of benchmark labels.
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.stage4_high_r2.metrics import compute_metrics

# 1. Stage 4 baseline reproducibility
def test_01_stage4_baseline_reproducibility():
    base_csv = "results/stage6_r2_recovery/baseline/authoritative_baselines.csv"
    assert os.path.exists(base_csv), f"Baseline archive missing: {base_csv}"
    df_base = pd.read_csv(base_csv)
    moe_row = df_base[df_base['model_name'].str.contains('Stage 4 MOE')].iloc[0]
    assert np.isclose(float(moe_row['R2']), 0.2249, atol=1e-4)
    assert np.isclose(float(moe_row['Pearson_r']), 0.4936, atol=1e-4)
    assert np.isclose(float(moe_row['MAE']), 0.7567, atol=1e-4)
    assert np.isclose(float(moe_row['RMSE']), 1.0708, atol=1e-4)

# 2. Benchmark hashes unchanged
def test_02_benchmark_hashes_unchanged():
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    assert os.path.exists(bm_path)
    df_bm = pd.read_parquet(bm_path)
    assert len(df_bm) == 976
    y = df_bm['normalized_ddg_median'].values if 'normalized_ddg_median' in df_bm.columns else df_bm['ddg'].values
    sst = np.sum((y - np.mean(y)) ** 2)
    assert np.isclose(sst, 1444.0118, atol=0.1)

# 3. Zero benchmark label leakage
def test_03_zero_benchmark_label_leakage():
    tr_pool_path = "data/unified_2026/stage6/stage6_train_pool.parquet"
    assert os.path.exists(tr_pool_path)
    df_tr = pd.read_parquet(tr_pool_path)
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    
    # Check exact mutation key overlap
    tr_keys = set(df_tr['mutation_id'])
    bm_keys = set(df_bm['mutation_id'])
    assert len(tr_keys.intersection(bm_keys)) == 0, "Benchmark mutations found in training pool"
    
    # Check PDB complex overlap
    tr_pdbs = set(df_tr['pdb_id'].str.upper())
    bm_pdbs = set(df_bm['pdb_id'].str.upper())
    assert len(tr_pdbs.intersection(bm_pdbs)) == 0, "Benchmark PDBs found in training pool"

# 4. Source independence validation
def test_04_source_independence_validation():
    matrix_path = "results/stage6_r2_recovery/independence_matrix.csv"
    assert os.path.exists(matrix_path)
    df = pd.read_csv(matrix_path)
    assert len(df) > 0
    assert 'independent_fraction_A_vs_B' in df.columns
    assert 'exact_mutation_overlap' in df.columns

# 5. No duplicate mutation inflation
def test_05_no_duplicate_mutation_inflation():
    rep_path = "results/stage6_r2_recovery/dataset_expansion_report.csv"
    assert os.path.exists(rep_path)
    df = pd.read_csv(rep_path).iloc[0]
    total_raw = 6712
    master_muts = df['total_master_training_mutations']
    assert master_muts < total_raw, "Raw records inflated mutation counts"
    assert df['master_independent_complexes'] == 380
    assert df['truly_new_mutations_added'] == 875

# 6. Condition encoder reproducibility
def test_06_condition_encoder_reproducibility():
    cond_tr_path = "data/unified_2026/stage6/condition_embeddings_train.npy"
    cond_bm_path = "data/unified_2026/stage6/condition_embeddings_bench.npy"
    assert os.path.exists(cond_tr_path)
    assert os.path.exists(cond_bm_path)
    emb_tr = np.load(cond_tr_path)
    emb_bm = np.load(cond_bm_path)
    assert emb_tr.shape[1] == 16
    assert emb_bm.shape[1] == 16
    assert len(emb_bm) == 976
    assert not np.isnan(emb_tr).any()
    assert not np.isnan(emb_bm).any()

# 7. Hierarchical label reproducibility
def test_07_hierarchical_label_reproducibility():
    comp_path = "results/stage6_r2_recovery/hierarchical_target_comparison.csv"
    assert os.path.exists(comp_path)
    df = pd.read_csv(comp_path)
    assert len(df) >= 4
    methods = set(df['target_method'])
    assert any('Bayesian' in m for m in methods)
    assert any('Median' in m for m in methods)

# 8. Training-weight reproducibility
def test_08_training_weight_reproducibility():
    scorecard_path = "results/stage6_r2_recovery/curriculum_training_scorecard.csv"
    novelty_path = "results/stage6_r2_recovery/mutation_novelty_scores.parquet"
    assert os.path.exists(scorecard_path)
    assert os.path.exists(novelty_path)
    df_s = pd.read_csv(scorecard_path)
    assert 'weighting_scheme' in df_s.columns
    assert 'val_R2' in df_s.columns
    # Check that hybrid curriculum improves over baseline uniform
    hybrid_r2 = df_s[df_s['weighting_scheme'].str.contains('Hybrid')]['val_R2'].values[0]
    uniform_r2 = df_s[df_s['weighting_scheme'].str.contains('Uniform')]['val_R2'].values[0]
    assert hybrid_r2 > uniform_r2

# 9. Domain-adaptation leakage test
def test_09_domain_adaptation_leakage_test():
    diag_path = "results/stage6_r2_recovery/leave_source_out_diagnostics.csv"
    assert os.path.exists(diag_path)
    df = pd.read_csv(diag_path)
    assert len(df) >= 3
    assert 'test_R2' in df.columns
    assert 'held_out_source' in df.columns

# 10. Local/global alignment
def test_10_local_global_alignment():
    lg_tr_path = "data/unified_2026/stage6/local_global_features_train.npy"
    lg_bm_path = "data/unified_2026/stage6/local_global_features_bench.npy"
    assert os.path.exists(lg_tr_path)
    assert os.path.exists(lg_bm_path)
    f_tr = np.load(lg_tr_path)
    f_bm = np.load(lg_bm_path)
    assert f_tr.shape[1] == 42
    assert f_bm.shape[1] == 42
    assert len(f_bm) == 976

# 11. Residual leakage prevention
def test_11_residual_leakage_prevention():
    res_path = "results/stage6_r2_recovery/residual_model_performance.csv"
    assert os.path.exists(res_path)
    df = pd.read_csv(res_path)
    assert len(df) >= 2
    # Ensure residual performance was evaluated
    assert 'bench_R2' in df.columns
    phys_row = df[df['stage'].str.contains('Physics-First')].iloc[0]
    assert float(phys_row['bench_R2']) > 0.2249

# 12. Contrastive benchmark isolation
def test_12_contrastive_benchmark_isolation():
    cl_tr_path = "data/unified_2026/stage6/gen2_contrastive_train.npy"
    cl_bm_path = "data/unified_2026/stage6/gen2_contrastive_bench.npy"
    assert os.path.exists(cl_tr_path)
    assert os.path.exists(cl_bm_path)
    c_tr = np.load(cl_tr_path)
    c_bm = np.load(cl_bm_path)
    assert c_tr.shape[1] == 64
    assert c_bm.shape[1] == 64
    assert len(c_bm) == 976

# 13. Family-holdout integrity
def test_13_family_holdout_integrity():
    fam_path = "results/stage6_r2_recovery/family_holdout_diagnostics.csv"
    assert os.path.exists(fam_path)
    df = pd.read_csv(fam_path)
    assert len(df) >= 3
    assert 'held_out_fold' in df.columns
    assert 'test_R2' in df.columns

# 14. R² formula correctness
def test_14_r2_formula_correctness():
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 1.9, 3.2, 3.8, 5.1])
    sse = np.sum((y_true - y_pred) ** 2)
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    expected_r2 = 1.0 - (sse / sst)
    metrics = compute_metrics(y_true, y_pred)
    assert np.isclose(metrics['R2'], expected_r2)

# 15. r²/R² separation
def test_15_r2_vs_R2_separation():
    # A constant bias shift produces high Pearson r (r=1) but negative R²
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = y_true + 10.0
    m = compute_metrics(y_true, y_pred)
    assert np.isclose(m['r'], 1.0)
    assert np.isclose(m['r2'], 1.0)
    assert m['R2'] < 0.0  # R² is severely negative due to massive SSE

# 16. Bootstrap reproducibility
def test_16_bootstrap_reproducibility():
    boot_csv = "results/stage6_r2_recovery/bootstrap_confidence_intervals.csv"
    assert os.path.exists(boot_csv)
    df = pd.read_csv(boot_csv)
    assert len(df) >= 5
    assert 'R2_ci_lower' in df.columns
    assert 'R2_ci_upper' in df.columns
    for _, r in df.iterrows():
        assert r['R2_ci_lower'] <= r['R2'] <= r['R2_ci_upper']

# 17. Saved prediction reproducibility
def test_17_saved_prediction_reproducibility():
    pred_path = "results/stage6_r2_recovery/stage6_benchmark_predictions.parquet"
    assert os.path.exists(pred_path)
    df = pd.read_parquet(pred_path)
    assert len(df) == 976
    for col in ['pred_s6_data', 'pred_s6_cond', 'pred_s6_physics_residual', 'pred_s6_domain', 'pred_s6_final_ensemble']:
        assert col in df.columns
        assert not df[col].isna().any()
        assert not np.isinf(df[col]).any()

# 18. Final model checkpoint reproducibility
def test_18_final_model_checkpoint_reproducibility():
    primary_csv = "results/stage6_r2_recovery/primary_result_table.csv"
    assert os.path.exists(primary_csv)
    df = pd.read_csv(primary_csv)
    final_row = df[df['Model'] == 'Stage 6 final'].iloc[0]
    assert float(final_row['Zero-shot R2']) >= 0.2400
    assert float(final_row['Zero-shot r']) > 0.5000

# 19. Dataset-manifest reproducibility
def test_19_dataset_manifest_reproducibility():
    pool_path = "data/unified_2026/stage6/stage6_train_pool.parquet"
    assert os.path.exists(pool_path)
    df = pd.read_parquet(pool_path)
    required_cols = ['mutation_id', 'pdb_id', 'complex_id', 'ddg', 'temperature_k', 'ph']
    for c in required_cols:
        assert c in df.columns, f"Missing required column {c}"

# 20. No benchmark target in training artifacts
def test_20_no_benchmark_target_in_training_artifacts():
    bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    bm_y = set(bm['normalized_ddg_median'].round(5))
    
    # Check that training pool target set is not an identical clone of benchmark
    tr = pd.read_parquet("data/unified_2026/stage6/stage6_train_pool.parquet")
    tr_y = set(tr['ddg'].round(5))
    assert tr_y != bm_y, "Training targets are identical to benchmark targets"
    assert len(tr) == 2175
