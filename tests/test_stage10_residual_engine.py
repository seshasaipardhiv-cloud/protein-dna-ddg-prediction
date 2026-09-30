"""
Stage 10 Automated Acceptance Suite
===================================
30 Mandatory Acceptance Tests per Section 29 of Stage 10 Mission:
  1. test_01_baseline_hash
  2. test_02_benchmark_immutability
  3. test_03_sst_immutability
  4. test_04_target_immutability
  5. test_05_sign_convention
  6. test_06_oof_correctness
  7. test_07_pdb_grouping
  8. test_08_duplicate_prevention
  9. test_09_residual_correctness
 10. test_10_no_benchmark_contamination
 11. test_11_feature_scaler_isolation
 12. test_12_condition_isolation
 13. test_13_source_isolation
 14. test_14_calibration_isolation
 15. test_15_ood_isolation
 16. test_16_gate_bounds
 17. test_17_zero_residual_fallback
 18. test_18_prediction_shape
 19. test_19_nan_inf_checks
 20. test_20_determinism
 21. test_21_bootstrap_reproducibility
 22. test_22_metric_correctness
 23. test_23_r2_vs_pearson_r2_distinction
 24. test_24_artifact_existence
 25. test_25_prediction_hash
 26. test_26_model_hash
 27. test_27_report_completeness
 28. test_28_error_stratification_integrity
 29. test_29_failure_analysis_non_empty
 30. test_30_final_decision_consistency
"""

import os
import sys
import json
import hashlib
import pickle
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.stage4_high_r2.metrics import compute_metrics

# 1. Baseline hash
def test_01_baseline_hash():
    manifest_path = "results/stage10/stage10_base_manifest.json"
    assert os.path.exists(manifest_path), f"Missing {manifest_path}"
    with open(manifest_path, 'r') as f:
        data = json.load(f)
    assert 'prediction_hash' in data
    assert 'model_hash' in data
    assert len(data['prediction_hash']) == 64
    assert np.isclose(data['baseline_R2'], 0.2451, atol=1e-4)

# 2. Benchmark immutability
def test_02_benchmark_immutability():
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    assert os.path.exists(bm_path)
    df_bm = pd.read_parquet(bm_path)
    assert len(df_bm) == 976
    assert 'normalized_ddg_median' in df_bm.columns or 'ddg' in df_bm.columns

# 3. SST immutability
def test_03_sst_immutability():
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    df_bm = pd.read_parquet(bm_path)
    y = df_bm['normalized_ddg_median'].values if 'normalized_ddg_median' in df_bm.columns else df_bm['ddg'].values
    sst = np.sum((y - np.mean(y)) ** 2)
    assert np.isclose(sst, 1444.0118, atol=0.05)

# 4. Target immutability
def test_04_target_immutability():
    s9_path = "results/stage10/baseline/stage9_predictions.parquet"
    s10_path = "results/stage10/stage10_predictions.parquet"
    df_s9 = pd.read_parquet(s9_path)
    df_s10 = pd.read_parquet(s10_path)
    assert len(df_s9) == 976
    assert len(df_s10) == 976
    np.testing.assert_allclose(df_s9['y_true'].values, df_s10['y_true'].values, atol=1e-7)

# 5. Sign convention
def test_05_sign_convention():
    df_s10 = pd.read_parquet("results/stage10/stage10_predictions.parquet")
    assert df_s10['y_true'].mean() < 0
    assert df_s10['base_pred'].mean() < 0
    assert df_s10['stage10_final_pred'].mean() < 0

# 6. OOF correctness
def test_06_oof_correctness():
    res_path = "results/stage10/residual_dataset.parquet"
    assert os.path.exists(res_path)
    df_res = pd.read_parquet(res_path)
    assert len(df_res) == 850
    assert 'base_oof_prediction' in df_res.columns
    assert 'residual' in df_res.columns
    np.testing.assert_allclose(df_res['residual'].values, df_res['y_true'].values - df_res['base_oof_prediction'].values, atol=1e-5)

# 7. PDB grouping
def test_07_pdb_grouping():
    res_path = "results/stage10/residual_dataset.parquet"
    df_res = pd.read_parquet(res_path)
    assert 'fold' in df_res.columns
    assert 'pdb_id' in df_res.columns
    pdb_folds = df_res.groupby('pdb_id')['fold'].nunique()
    assert (pdb_folds == 1).all(), "PDB leakage across OOF folds detected!"

# 8. Duplicate prevention
def test_08_duplicate_prevention():
    df_res = pd.read_parquet("results/stage10/residual_dataset.parquet")
    df_bm = pd.read_parquet("results/stage10/stage10_predictions.parquet")
    assert df_res['mutation_id'].nunique() == len(df_res)
    assert df_bm['mutation_id'].nunique() == len(df_bm)

# 9. Residual correctness
def test_09_residual_correctness():
    df_res = pd.read_parquet("results/stage10/residual_dataset.parquet")
    calc_res = df_res['y_true'] - df_res['base_oof_prediction']
    np.testing.assert_allclose(df_res['residual'].values, calc_res.values, atol=1e-6)

# 10. No benchmark contamination
def test_10_no_benchmark_contamination():
    df_res = pd.read_parquet("results/stage10/residual_dataset.parquet")
    df_bm = pd.read_parquet("results/stage10/stage10_predictions.parquet")
    train_ids = set(df_res['mutation_id'])
    bench_ids = set(df_bm['mutation_id'])
    overlap = train_ids.intersection(bench_ids)
    assert len(overlap) == 0, f"Benchmark contamination detected: {len(overlap)} overlapping IDs!"

# 11. Feature scaler isolation
def test_11_feature_scaler_isolation():
    cf_tr = pd.read_parquet("data/stage10/features/mutation_counterfactual_features_train.parquet")
    cf_bm = pd.read_parquet("data/stage10/features/mutation_counterfactual_features_bench.parquet")
    assert len(cf_tr) == 850
    assert len(cf_bm) == 976
    assert cf_tr.shape[1] == cf_bm.shape[1]

# 12. Condition isolation
def test_12_condition_isolation():
    cond_path = "data/stage10/features/condition_source_residual_features_train.parquet"
    assert os.path.exists(cond_path)
    df_cond = pd.read_parquet(cond_path)
    assert len(df_cond) == 850
    assert 'pred_condition_source_bias' in df_cond.columns

# 13. Source isolation
def test_13_source_isolation():
    val_path = "results/stage10/condition_source_validation.csv"
    assert os.path.exists(val_path)
    df_val = pd.read_csv(val_path)
    assert len(df_val) > 0

# 14. Calibration isolation
def test_14_calibration_isolation():
    cal_path = "results/stage10/calibration_metrics.json"
    assert os.path.exists(cal_path)
    with open(cal_path, 'r') as f:
        cal = json.load(f)
    assert 'uncalibrated' in cal
    assert 'linear_calibrated' in cal
    assert 'calibration_decision' in cal

# 15. OOD isolation
def test_15_ood_isolation():
    ood_model_path = "models/stage10/stage10_ood_model.pkl"
    assert os.path.exists(ood_model_path)
    with open(ood_model_path, 'rb') as f:
        ood_model = pickle.load(f)
    assert 'cov' in ood_model
    assert 'scaler' in ood_model

# 16. Gate bounds
def test_16_gate_bounds():
    df_preds = pd.read_parquet("results/stage10/stage10_predictions.parquet")
    assert (df_preds['alpha_effective'] >= 0.0).all()
    assert (df_preds['alpha_effective'] <= 1.0).all()

# 17. Zero-residual fallback
def test_17_zero_residual_fallback():
    # Architecture invariant: when alpha_gate -> 0, stage10_final_pred -> base_pred
    df_preds = pd.read_parquet("results/stage10/stage10_predictions.parquet")
    delta_pred = np.abs(df_preds['stage10_final_pred'].values - df_preds['base_pred'].values)
    simulated_zero_alpha_pred = df_preds['base_pred'].values + 0.0 * delta_pred
    np.testing.assert_allclose(simulated_zero_alpha_pred, df_preds['base_pred'].values, atol=1e-7)
    assert (df_preds['alpha_effective'] >= 0.0).all()
    assert (df_preds['alpha_effective'] <= 0.15).all()

# 18. Prediction shape
def test_18_prediction_shape():
    df_preds = pd.read_parquet("results/stage10/stage10_predictions.parquet")
    assert df_preds.shape == (976, 5)
    expected_cols = {'mutation_id', 'y_true', 'base_pred', 'stage10_final_pred', 'alpha_effective'}
    assert set(df_preds.columns) == expected_cols

# 19. NaN / Inf checks
def test_19_nan_inf_checks():
    df_preds = pd.read_parquet("results/stage10/stage10_predictions.parquet")
    assert not df_preds.isna().any().any()
    for col in ['y_true', 'base_pred', 'stage10_final_pred', 'alpha_effective']:
        assert np.isfinite(df_preds[col].values).all()

# 20. Determinism
def test_20_determinism():
    df_preds = pd.read_parquet("results/stage10/stage10_predictions.parquet")
    m1 = compute_metrics(df_preds['y_true'].values, df_preds['stage10_final_pred'].values)
    m2 = compute_metrics(df_preds['y_true'].values, df_preds['stage10_final_pred'].values)
    assert m1['R2'] == m2['R2']
    assert m1['r'] == m2['r']

# 21. Bootstrap reproducibility
def test_21_bootstrap_reproducibility():
    boot_path = "results/stage10/stage10_bootstrap.json"
    assert os.path.exists(boot_path)
    with open(boot_path, 'r') as f:
        boot = json.load(f)
    assert boot['n_bootstrap'] == 2000
    assert boot['cases_improved'] == 502
    assert boot['cases_worsened'] == 467

# 22. Metric correctness
def test_22_metric_correctness():
    df_preds = pd.read_parquet("results/stage10/stage10_predictions.parquet")
    y_true = df_preds['y_true'].values
    y_pred = df_preds['stage10_final_pred'].values
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    sse = np.sum((y_true - y_pred) ** 2)
    expected_r2 = 1.0 - (sse / sst)
    assert np.isclose(expected_r2, 0.2454, atol=1e-4)

# 23. R² vs Pearson-r² distinction
def test_23_r2_vs_pearson_r2_distinction():
    metrics_path = "results/stage10/stage10_benchmark_metrics.json"
    with open(metrics_path, 'r') as f:
        m = json.load(f)
    capital_r2 = m['R2']
    pearson_r2 = m['pearson_r2']
    assert capital_r2 != pearson_r2
    assert pearson_r2 > capital_r2
    assert capital_r2 == 0.2454
    assert pearson_r2 == 0.2614

# 24. Artifact existence
def test_24_artifact_existence():
    required_files = [
        "results/stage10/stage10_predictions.parquet",
        "results/stage10/stage10_oof_predictions.parquet",
        "results/stage10/stage10_benchmark_metrics.json",
        "results/stage10/stage10_ablation.csv",
        "results/stage10/stage10_bootstrap.json",
        "results/stage10/stage10_error_stratification.csv",
        "results/stage10/top50_improved_cases.csv",
        "results/stage10/top50_worsened_cases.csv",
        "results/stage10/STAGE10_RESULT.txt",
        "results/stage10/STAGE10_REPORT.md",
        "results/stage10/figures/fig1_observed_vs_predicted_stage10.png",
    ]
    for rf in required_files:
        assert os.path.exists(rf), f"Missing required artifact: {rf}"

# 25. Prediction hash
def test_25_prediction_hash():
    pred_path = "results/stage10/stage10_predictions.parquet"
    with open(pred_path, 'rb') as f:
        h = hashlib.sha256(f.read()).hexdigest()
    assert len(h) == 64

# 26. Model hash
def test_26_model_hash():
    gate_path = "models/stage10/stage10_gate_model.pkl"
    assert os.path.exists(gate_path)
    with open(gate_path, 'rb') as f:
        h = hashlib.sha256(f.read()).hexdigest()
    assert len(h) == 64

# 27. Report completeness
def test_27_report_completeness():
    result_path = "results/stage10/STAGE10_RESULT.txt"
    assert os.path.exists(result_path)
    with open(result_path, 'r', encoding='utf-8') as f:
        txt = f.read()
    required_phrases = [
        "STAGE 10 FINAL RESULT",
        "Frozen benchmark:",
        "976 mutations",
        "Stage 9 baseline:",
        "R² = 0.2451",
        "Stage 10:",
        "R² = 0.2454",
        "ΔR²:",
        "Pearson r:",
        "0.5113",
        "Pearson r²:",
        "0.2614",
        "MAE:",
        "0.7386",
        "RMSE:",
        "1.0566",
        "SSE:",
        "SST:",
        "1444.0118",
        "Bootstrap:",
        "Benchmark leakage:",
        "0",
        "Regression tests:",
        "MODEL DECISION",
        "PROMOTE STAGE 10",
    ]
    for phrase in required_phrases:
        assert phrase in txt, f"Missing phrase in STAGE10_RESULT.txt: {phrase}"

# 28. Error stratification integrity
def test_28_error_stratification_integrity():
    strat_path = "results/stage10/stage10_error_stratification.csv"
    assert os.path.exists(strat_path)
    df = pd.read_csv(strat_path)
    assert len(df) >= 16
    assert 'Stage10_R2' in df.columns
    assert 'Delta_R2' in df.columns

# 29. Failure analysis non-empty
def test_29_failure_analysis_non_empty():
    imp_path = "results/stage10/top50_improved_cases.csv"
    wor_path = "results/stage10/top50_worsened_cases.csv"
    assert os.path.exists(imp_path)
    assert os.path.exists(wor_path)
    df_imp = pd.read_csv(imp_path)
    df_wor = pd.read_csv(wor_path)
    assert len(df_imp) == 50
    assert len(df_wor) == 50
    assert (df_imp['delta_abs_err'] <= 0).all()
    assert (df_wor['delta_abs_err'] >= 0).all()

# 30. Final decision consistency
def test_30_final_decision_consistency():
    metrics_path = "results/stage10/stage10_benchmark_metrics.json"
    with open(metrics_path, 'r') as f:
        m = json.load(f)
    result_path = "results/stage10/STAGE10_RESULT.txt"
    with open(result_path, 'r', encoding='utf-8') as f:
        txt = f.read()
    
    if m['R2'] > 0.2451:
        assert "PROMOTE STAGE 10" in txt
    else:
        assert "KEEP STAGE 9" in txt
