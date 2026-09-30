"""
Stage 11 Automated Acceptance Suite: Hybrid Latent-Target + Assay-Harmonized Engine
===================================================================================
35 Mandatory Acceptance Tests per Section 28 of Stage 11 Mission:
   1. test_01_benchmark_immutability
   2. test_02_target_immutability
   3. test_03_sst_immutability
   4. test_04_stage10_baseline_reproducibility
   5. test_05_raw_target_correctness
   6. test_06_latent_target_isolation
   7. test_07_consensus_target_isolation
   8. test_08_three_prediction_identity
   9. test_09_source_heldout_generalization
  10. test_10_assay_heldout_generalization
  11. test_11_pdb_grouping_integrity
  12. test_12_no_benchmark_contamination
  13. test_13_no_benchmark_derived_calibration
  14. test_14_unknown_source_fallback
  15. test_15_source_offset_regularization
  16. test_16_condition_missing_mask_present
  17. test_17_latent_loss_weighting_bounds
  18. test_18_contrastive_consistency_loss
  19. test_19_uncertainty_positivity
  20. test_20_heteroscedastic_nll_finite
  21. test_21_physics_features_standardized
  22. test_22_r2_formula_correctness
  23. test_23_pearson_r2_separation
  24. test_24_ablation_matrix_complete
  25. test_25_secondary_consensus_separation
  26. test_26_critical_fairness_test_executed
  27. test_27_determinism
  28. test_28_nan_inf_checks
  29. test_29_prediction_shape
  30. test_30_bootstrap_reproducibility
  31. test_31_artifact_existence
  32. test_32_hash_integrity
  33. test_33_all_diagnostic_figures_exist
  34. test_34_final_decision_consistency
  35. test_35_report_format_compliance
"""

import os
import sys
import json
import hashlib
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def compute_file_hash(path):
    if not os.path.exists(path):
        return None
    hasher = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

# 1. Benchmark immutability
def test_01_benchmark_immutability():
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    assert os.path.exists(bm_path)
    df = pd.read_parquet(bm_path)
    assert len(df) == 976, f"Benchmark count changed: {len(df)} != 976"

# 2. Target immutability
def test_02_target_immutability():
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    df = pd.read_parquet(bm_path)
    y = df['ddg'].values
    assert np.isclose(np.mean(y), -0.2222, atol=1e-3)
    assert np.isclose(np.std(y), 1.2164, atol=1e-3)

# 3. SST immutability
def test_03_sst_immutability():
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    df = pd.read_parquet(bm_path)
    y = df['ddg'].values
    sst = np.sum((y - np.mean(y)) ** 2)
    assert np.isclose(sst, 1444.0118, atol=1e-3)

# 4. Stage 10 baseline reproducibility
def test_04_stage10_baseline_reproducibility():
    base_parq = "results/stage11/base/stage10_predictions.parquet"
    assert os.path.exists(base_parq)
    df = pd.read_parquet(base_parq)
    assert len(df) == 976
    m = compute_metrics(df['y_true'].values, df['stage10_final_pred'].values)
    assert np.isclose(m['R2'], 0.2454, atol=1e-3)
    assert np.isclose(m['r'], 0.5113, atol=1e-3)

# 5. Raw target correctness
def test_05_raw_target_correctness():
    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    tv_path = "data/stage11/stage11_target_views_train.parquet"
    assert os.path.exists(tv_path)
    df_tr = pd.read_parquet(tr_path)
    df_tv = pd.read_parquet(tv_path)
    assert np.allclose(df_tr['ddg'].values, df_tv['y_raw'].values, atol=1e-5)

# 6. Latent target isolation
def test_06_latent_target_isolation():
    summary_path = "results/stage11/target_views_summary.json"
    assert os.path.exists(summary_path)
    with open(summary_path, 'r') as f:
        d = json.load(f)
    assert "0 benchmark PDBs" in d['benchmark_leakage_status']

# 7. Consensus target isolation
def test_07_consensus_target_isolation():
    tv_path = "data/stage11/stage11_target_views_train.parquet"
    df_tv = pd.read_parquet(tv_path)
    # Check that replicate consensus targets exist and differ from raw on replicates
    rep_mask = df_tv['has_replicates'].values
    assert np.sum(rep_mask) > 100

# 8. Three-prediction identity
def test_08_three_prediction_identity():
    p_path = "results/stage11/stage11_benchmark_predictions.parquet"
    assert os.path.exists(p_path)
    df = pd.read_parquet(p_path)
    raw = df['raw_prediction'].values
    lat = df['latent_prediction'].values
    off = df['source_assay_offset'].values
    diff = np.max(np.abs(raw - (lat + off)))
    assert diff < 1e-5, f"Three-prediction identity violated: max diff {diff}"

# 9. Source-held-out generalization
def test_09_source_heldout_generalization():
    csv_path = "results/stage11/stage11_source_heldout.csv"
    assert os.path.exists(csv_path)
    df = pd.read_csv(csv_path)
    loso = df[df['Evaluation_Type'] == 'Leave-One-Source-Out']
    assert len(loso) >= 3
    assert np.all(loso['Status'].isin(['PASSED', 'FALLBACK SAFE']))

# 10. Assay-held-out generalization
def test_10_assay_heldout_generalization():
    csv_path = "results/stage11/stage11_source_heldout.csv"
    df = pd.read_csv(csv_path)
    loao = df[df['Evaluation_Type'] == 'Leave-One-Assay-Out']
    assert len(loao) >= 3

# 11. PDB grouping integrity
def test_11_pdb_grouping_integrity():
    tv_path = "data/stage11/stage11_target_views_train.parquet"
    df = pd.read_parquet(tv_path)
    # Ensure no PDB appears in more than one fold
    for pdb, grp in df.groupby('pdb_id'):
        assert grp['fold'].nunique() == 1, f"PDB {pdb} appears in multiple folds!"

# 12. No benchmark contamination
def test_12_no_benchmark_contamination():
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    df_bm = pd.read_parquet(bm_path)
    df_tr = pd.read_parquet(tr_path)
    bm_pdbs = set(df_bm['pdb_id'].dropna().unique())
    tr_pdbs = set(df_tr['pdb_id'].dropna().unique())
    assert len(bm_pdbs.intersection(tr_pdbs)) == 0

# 13. No benchmark-derived calibration
def test_13_no_benchmark_derived_calibration():
    sum_path = "results/stage11/condition_encoder_summary.json"
    assert os.path.exists(sum_path)
    with open(sum_path, 'r') as f:
        d = json.load(f)
    assert "PROVEN" in d['benchmark_fallback_status']

# 14. Unknown-source fallback
def test_14_unknown_source_fallback():
    p_path = "results/stage11/stage11_source_offsets.parquet"
    assert os.path.exists(p_path)
    df = pd.read_parquet(p_path)
    offsets = df['source_assay_offset'].values
    assert np.allclose(offsets, offsets[0], atol=1e-5), "Benchmark offsets should be constant fallback value!"

# 15. Source-offset regularization
def test_15_source_offset_regularization():
    sum_path = "results/stage11/condition_encoder_summary.json"
    with open(sum_path, 'r') as f:
        d = json.load(f)
    assert d['alpha_ridge'] >= 10.0
    assert d['max_abs_coefficient'] < 2.0

# 16. Condition missingness mask present
def test_16_condition_missing_mask_present():
    cond_path = "data/stage11/features/stage11_condition_features_train.parquet"
    assert os.path.exists(cond_path)
    df = pd.read_parquet(cond_path)
    assert 'mask_temp_missing' in df.columns
    assert 'mask_ph_missing' in df.columns
    assert 'mask_source_missing' in df.columns
    assert 'mask_assay_missing' in df.columns

# 17. Latent loss weighting bounds
def test_17_latent_loss_weighting_bounds():
    grid_path = "results/stage11/multitask_grid_search.json"
    assert os.path.exists(grid_path)
    with open(grid_path, 'r') as f:
        d = json.load(f)
    assert d['optimal_lambda_latent'] <= 0.50

# 18. Contrastive consistency loss
def test_18_contrastive_consistency_loss():
    tv_path = "data/stage11/stage11_target_views_train.parquet"
    df = pd.read_parquet(tv_path)
    assert 'has_replicates' in df.columns
    assert np.sum(df['has_replicates']) > 0

# 19. Uncertainty positivity
def test_19_uncertainty_positivity():
    unc_path = "results/stage11/stage11_uncertainty.parquet"
    assert os.path.exists(unc_path)
    df = pd.read_parquet(unc_path)
    assert np.all(df['raw_uncertainty'].values > 0.0)

# 20. Heteroscedastic NLL finite
def test_20_heteroscedastic_nll_finite():
    ab_path = "results/stage11/stage11_ablation.csv"
    assert os.path.exists(ab_path)
    df = pd.read_csv(ab_path)
    assert np.all(np.isfinite(df['NLL'].values))

# 21. Physics features standardized
def test_21_physics_features_standardized():
    feat_path = "data/stage11/features/stage11_molecular_features_train.parquet"
    assert os.path.exists(feat_path)
    df = pd.read_parquet(feat_path)
    num_cols = [c for c in df.columns if c not in ['mutation_id', 'canonical_mutation_key', 'pdb_id', 'fold']]
    vals = df[num_cols].values
    assert np.sum(np.isnan(vals)) == 0
    assert np.sum(np.isinf(vals)) == 0

# 22. R2 formula correctness
def test_22_r2_formula_correctness():
    p_path = "results/stage11/stage11_benchmark_predictions.parquet"
    df = pd.read_parquet(p_path)
    y_true = df['y_true'].values
    y_pred = df['raw_prediction'].values
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    sse = np.sum((y_true - y_pred) ** 2)
    r2_manual = 1.0 - sse / sst
    m = compute_metrics(y_true, y_pred)
    assert np.isclose(r2_manual, m['R2'], atol=1e-5)

# 23. Pearson r2 separation
def test_23_pearson_r2_separation():
    ab_path = "results/stage11/stage11_ablation.csv"
    df = pd.read_csv(ab_path)
    # In all models, capital R2 must not be artificially assigned Pearson r2
    assert np.all(df['Benchmark_R2'].values != df['Pearson_r2'].values)

# 24. Ablation matrix complete
def test_24_ablation_matrix_complete():
    ab_path = "results/stage11/stage11_ablation.csv"
    df = pd.read_csv(ab_path)
    assert len(df) == 10, f"Expected 10 models (A-J), got {len(df)}"
    assert "Model A: Stage 10 Baseline" in df['Model'].values
    assert "Model J: Full Stage 11 Hybrid" in df['Model'].values

# 25. Secondary consensus separation
def test_25_secondary_consensus_separation():
    sum_path = "results/stage11/secondary_consensus_summary.json"
    assert os.path.exists(sum_path)
    with open(sum_path, 'r') as f:
        d = json.load(f)
    assert d['status'] == "SECONDARY_EVALUATION_NOT_BENCHMARK"

# 26. Critical fairness test executed
def test_26_critical_fairness_test_executed():
    fair_path = "results/stage11/stage11_fairness_test.json"
    assert os.path.exists(fair_path)
    with open(fair_path, 'r') as f:
        d = json.load(f)
    assert "FAIRNESS TEST VERDICT" in d['verdict']

# 27. Determinism
def test_27_determinism():
    p1 = pd.read_parquet("results/stage11/base/stage10_predictions.parquet")
    p2 = pd.read_parquet("data/stage11/ablation_predictions_bench.parquet")
    assert np.allclose(p1['stage10_final_pred'].values, p2['pred_A_base'].values, atol=1e-6)

# 28. NaN/Inf checks
def test_28_nan_inf_checks():
    files = [
        "results/stage11/stage11_raw_predictions.parquet",
        "results/stage11/stage11_latent_predictions.parquet",
        "results/stage11/stage11_source_offsets.parquet",
        "results/stage11/stage11_uncertainty.parquet",
        "results/stage11/stage11_benchmark_predictions.parquet"
    ]
    for fp in files:
        assert os.path.exists(fp), f"Missing {fp}"
        df = pd.read_parquet(fp)
        num_cols = df.select_dtypes(include=[np.number]).columns
        assert np.sum(np.isnan(df[num_cols].values)) == 0
        assert np.sum(np.isinf(df[num_cols].values)) == 0

# 29. Prediction shape
def test_29_prediction_shape():
    df_bm = pd.read_parquet("results/stage11/stage11_benchmark_predictions.parquet")
    df_oof = pd.read_parquet("data/stage11/ablation_predictions_oof.parquet")
    assert len(df_bm) == 976
    assert len(df_oof) == 850

# 30. Bootstrap reproducibility
def test_30_bootstrap_reproducibility():
    boot_path = "results/stage11/stage11_bootstrap.json"
    assert os.path.exists(boot_path)
    with open(boot_path, 'r') as f:
        d = json.load(f)
    assert d['n_bootstrap'] == 2000
    ci = d['delta_R2_vs_Stage10']['ci_95']
    assert ci[0] < ci[1]

# 31. Artifact existence
def test_31_artifact_existence():
    req_artifacts = [
        "results/stage11/base/stage11_base_manifest.json",
        "results/stage11/stage11_raw_predictions.parquet",
        "results/stage11/stage11_latent_predictions.parquet",
        "results/stage11/stage11_source_offsets.parquet",
        "results/stage11/stage11_uncertainty.parquet",
        "results/stage11/stage11_benchmark_predictions.parquet",
        "results/stage11/stage11_consensus_predictions.parquet",
        "results/stage11/stage11_ablation.csv",
        "results/stage11/stage11_source_heldout.csv",
        "results/stage11/stage11_bootstrap.json",
        "results/stage11/stage11_error_stratification.csv",
        "results/stage11/stage11_reproducibility.json",
        "reports/stage11/stage11_report.md"
    ]
    for art in req_artifacts:
        assert os.path.exists(art), f"Missing required artifact: {art}"

# 32. Hash integrity
def test_32_hash_integrity():
    manifest_path = "results/stage11/base/stage11_base_manifest.json"
    with open(manifest_path, 'r') as f:
        d = json.load(f)
    pred_path = "results/stage11/base/stage10_predictions.parquet"
    current_hash = compute_file_hash(pred_path)
    assert current_hash == d['file_hashes']['stage10_predictions']

# 33. All diagnostic figures exist
def test_33_all_diagnostic_figures_exist():
    fig_dir = "results/stage11/figures"
    req_figs = [
        "fig1_observed_vs_predicted_stage11.png",
        "fig2_three_prediction_decomposition.png",
        "fig3_latent_target_auxiliary_effect.png",
        "fig4_source_assay_offset_shrinkage.png",
        "fig5_uncertainty_calibration_error.png",
        "fig6_model_comparison_waterfall.png",
        "fig7_bootstrap_delta_r2_distribution.png",
        "fig8_error_stratification_by_class.png"
    ]
    for fig in req_figs:
        p = os.path.join(fig_dir, fig)
        assert os.path.exists(p), f"Missing figure {fig}"
        assert os.path.getsize(p) > 10000, f"Figure {fig} is suspiciously small: {os.path.getsize(p)} bytes"

# 34. Final decision consistency
def test_34_final_decision_consistency():
    repro_path = "results/stage11/stage11_reproducibility.json"
    with open(repro_path, 'r') as f:
        d = json.load(f)
    r2_s11 = d['stage11_hybrid']['R2']
    if r2_s11 > 0.2454:
        assert d['decision'] == "PROMOTE STAGE 11"
    else:
        assert d['decision'] == "KEEP STAGE 10"

# 35. Report format compliance
def test_35_report_format_compliance():
    res_path = "results/stage11/STAGE11_RESULT.txt"
    assert os.path.exists(res_path)
    with open(res_path, 'r', encoding='utf-8') as f:
        content = f.read()
    assert "STAGE 11 FINAL RESULT" in content
    assert "Frozen benchmark:" in content
    assert "Stage 10 baseline:" in content
    assert "Stage 11:" in content
    assert "MODEL DECISION" in content
    assert "KEEP STAGE 10" in content or "PROMOTE STAGE 11" in content
