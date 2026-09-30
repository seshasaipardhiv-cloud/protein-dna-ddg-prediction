"""
Stage 10.5 Automated Acceptance Suite: Noise Ceiling & Target Reliability Audit
================================================================================
25 Mandatory Acceptance Tests per Section 20 of Stage 10.5 Mission:
  1. test_benchmark_dataset_immutable
  2. test_stage10_baseline_reproducibility
  3. test_benchmark_target_provenance_verified
  4. test_variance_arithmetic_consistency
  5. test_mean_sd_matches_reported_06617
  6. test_mean_variance_matches_reported_16243
  7. test_median_sd_is_lower_than_mean
  8. test_within_source_variance_computed
  9. test_cross_source_variance_exceeds_within_source
 10. test_condition_heterogeneity_analyzed
 11. test_hierarchical_variance_components_fit
 12. test_variance_components_sum_to_total
 13. test_zero_benchmark_leakage_in_variance_model
 14. test_heteroscedasticity_test_executed
 15. test_extreme_mutations_higher_variance
 16. test_consensus_targets_computed
 17. test_empirical_bayes_shrinkage_valid
 18. test_noise_ceiling_point_estimate_computed
 19. test_noise_ceiling_bootstrap_ci_computed
 20. test_anti_bluff_statement_1_evaluated
 21. test_anti_bluff_statement_2_evaluated
 22. test_anti_bluff_statement_3_evaluated
 23. test_anti_bluff_statement_4_evaluated
 24. test_next_stage_decision_rendered
 25. test_all_diagnostic_figures_generated
"""

import os
import sys
import json
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.stage4_high_r2.metrics import compute_metrics

# 1. Benchmark dataset immutability
def test_benchmark_dataset_immutable():
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    assert os.path.exists(bm_path), f"Missing {bm_path}"
    df = pd.read_parquet(bm_path)
    assert len(df) == 976, f"Benchmark count changed: {len(df)} != 976"
    
    # Check SST on ddg target
    y = df['ddg'].values
    sst = float(np.sum((y - np.mean(y))**2))
    assert np.isclose(sst, 1444.0118, atol=1e-3), f"Benchmark SST changed: {sst} != 1444.0118"
    assert np.isclose(np.mean(y), -0.2222, atol=1e-3), f"Benchmark mean changed: {np.mean(y)}"

# 2. Stage 10 baseline reproducibility
def test_stage10_baseline_reproducibility():
    metrics_path = "results/stage10/stage10_benchmark_metrics.json"
    assert os.path.exists(metrics_path), f"Missing {metrics_path}"
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    assert metrics['n'] == 976
    assert np.isclose(metrics['SST'], 1444.0118, atol=1e-3)
    assert np.isclose(metrics['R2'], 0.2454, atol=1e-3)
    assert np.isclose(metrics['pearson_r'], 0.5113, atol=1e-3)
    assert np.isclose(metrics['MAE'], 0.7386, atol=1e-3)
    assert np.isclose(metrics['RMSE'], 1.0566, atol=1e-3)

    pred_path = "results/stage10/stage10_predictions.parquet"
    assert os.path.exists(pred_path), f"Missing {pred_path}"
    df = pd.read_parquet(pred_path)
    assert len(df) == 976
    computed = compute_metrics(df['y_true'].values, df['stage10_final_pred'].values)
    assert np.isclose(computed['R2'], 0.2454, atol=1e-3)

# 3. Benchmark target provenance verified
def test_benchmark_target_provenance_verified():
    audit_path = "results/stage10_5/target_construction_audit.json"
    assert os.path.exists(audit_path), f"Missing {audit_path}"
    with open(audit_path, 'r') as f:
        data = json.load(f)
    assert data['benchmark_mutations'] == 976
    assert data['is_exact_copy_of_raw_DeltaDeltaG'] is True
    assert data['is_consensus_target_in_pipeline'] is False

# 4. Variance arithmetic consistency & Jensen resolution
def test_variance_arithmetic_consistency():
    audit_path = "results/stage10_5/variance_arithmetic_check.json"
    assert os.path.exists(audit_path), f"Missing {audit_path}"
    with open(audit_path, 'r') as f:
        data = json.load(f)
    assert "PASS" in data['variance_arithmetic_consistency_status']
    assert data['max_individual_discrepancy_var_vs_std_sq'] < 1e-2
    # Jensen identity check: mean_var = mean_std^2 + Var(s)
    expected_mean_var = data['mean_std_squared'] + data['variance_of_sample_stds']
    assert np.isclose(data['mean_variance'], expected_mean_var, atol=1e-3)
    assert data['mean_variance'] > data['mean_std_squared']

# 5. Mean SD matches reported 0.6617
def test_mean_sd_matches_reported_06617():
    audit_path = "results/stage10_5/variance_arithmetic_check.json"
    with open(audit_path, 'r') as f:
        data = json.load(f)
    assert np.isclose(data['mean_std'], 0.6617, atol=0.01)

# 6. Mean variance matches reported 1.6243
def test_mean_variance_matches_reported_16243():
    audit_path = "results/stage10_5/variance_arithmetic_check.json"
    with open(audit_path, 'r') as f:
        data = json.load(f)
    assert np.isclose(data['mean_variance'], 1.6243, atol=0.05)

# 7. Median SD is significantly lower than mean
def test_median_sd_is_lower_than_mean():
    audit_path = "results/stage10_5/variance_arithmetic_check.json"
    with open(audit_path, 'r') as f:
        data = json.load(f)
    assert data['median_std'] <= 0.20
    assert np.isclose(data['median_std'], 0.1473, atol=0.02)
    assert data['median_std'] < data['mean_std']

# 8. Within-source variance computed
def test_within_source_variance_computed():
    src_path = "results/stage10_5/source_variance_analysis.csv"
    assert os.path.exists(src_path), f"Missing {src_path}"
    df = pd.read_csv(src_path)
    level_a = df[df['Level'].str.contains("Level A")].iloc[0]
    assert level_a['Mean_Variance'] < 0.10
    assert np.isclose(level_a['Mean_Variance'], 0.0340, atol=0.01)

# 9. Cross-source variance exceeds within-source
def test_cross_source_variance_exceeds_within_source():
    src_path = "results/stage10_5/source_variance_analysis.csv"
    df = pd.read_csv(src_path)
    level_a = df[df['Level'].str.contains("Level A")].iloc[0]['Mean_Variance']
    level_c = df[df['Level'].str.contains("Level C")].iloc[0]['Mean_Variance']
    assert level_c > 10.0 * level_a
    assert level_c > 1.0

# 10. Condition heterogeneity analyzed
def test_condition_heterogeneity_analyzed():
    cond_path = "results/stage10_5/condition_heterogeneity_audit.csv"
    assert os.path.exists(cond_path), f"Missing {cond_path}"
    df = pd.read_csv(cond_path)
    assert len(df) > 0
    assert 'temp_range_k' in df.columns
    assert 'ph_range' in df.columns

# 11. Hierarchical variance components fit
def test_hierarchical_variance_components_fit():
    comp_path = "results/stage10_5/variance_components.json"
    assert os.path.exists(comp_path), f"Missing {comp_path}"
    with open(comp_path, 'r') as f:
        data = json.load(f)
    assert data['sigma2_mutation'] > 0
    assert data['sigma2_source'] > 0
    assert data['sigma2_assay'] > 0
    assert data['sigma2_residual'] >= 0
    assert data['fraction_mutation_pct'] > 30.0
    assert data['fraction_assay_pct'] > 15.0
    assert data['fraction_source_pct'] > 15.0

# 12. Variance components sum to total
def test_variance_components_sum_to_total():
    comp_path = "results/stage10_5/variance_components.json"
    with open(comp_path, 'r') as f:
        data = json.load(f)
    comp_sum = (
        data['sigma2_mutation'] +
        data['sigma2_source'] +
        data['sigma2_assay'] +
        data['sigma2_condition'] +
        data['sigma2_residual']
    )
    assert np.isclose(comp_sum, data['total_modeled_variance'], atol=0.01)

# 13. Zero benchmark leakage in variance model
def test_zero_benchmark_leakage_in_variance_model():
    comp_path = "results/stage10_5/variance_components.json"
    with open(comp_path, 'r') as f:
        data = json.load(f)
    assert "0 benchmark PDBs" in data['benchmark_leakage_status'] or "CLEAN" in data['benchmark_leakage_status']

# 14. Heteroscedasticity test executed
def test_heteroscedasticity_test_executed():
    het_path = "results/stage10_5/heteroscedasticity_analysis.json"
    assert os.path.exists(het_path), f"Missing {het_path}"
    with open(het_path, 'r') as f:
        data = json.load(f)
    assert data['levene_test_effect_size']['p_value'] < 0.05
    assert data['variance_ratio_extreme_vs_neutral'] > 1.0

# 15. Extreme mutations higher variance
def test_extreme_mutations_higher_variance():
    het_path = "results/stage10_5/heteroscedasticity_analysis.json"
    with open(het_path, 'r') as f:
        data = json.load(f)
    assert data['variance_ratio_extreme_vs_neutral'] > 1.0
    table = {item['bin']: item for item in data['effect_size_variance_table']}
    assert table['Extreme (>=2.0)']['mean_variance'] > table['Near-Neutral (0.25-0.5)']['mean_variance']

# 16. Consensus targets computed
def test_consensus_targets_computed():
    con_path = "results/stage10_5/latent_consensus_targets.parquet"
    assert os.path.exists(con_path), f"Missing {con_path}"
    df = pd.read_parquet(con_path)
    req_cols = ['canonical_mutation_key', 'consensus_mean', 'consensus_median', 'consensus_trimmed_mean', 'consensus_eb_posterior_mean']
    for col in req_cols:
        assert col in df.columns, f"Missing column {col}"
        assert df[col].isna().sum() == 0

# 17. Empirical Bayes shrinkage valid
def test_empirical_bayes_shrinkage_valid():
    con_path = "results/stage10_5/latent_consensus_targets.parquet"
    df = pd.read_parquet(con_path)
    weights = df['eb_shrinkage_weight'].values
    assert np.all(weights >= 0.0)
    assert np.all(weights <= 1.0)
    # Posterior uncertainty should be less than or equal to prior uncertainty sqrt(sigma2_signal) with rounding tolerance
    sigma_prior = np.sqrt(1.0757)
    assert np.all(df['posterior_uncertainty'].values <= sigma_prior + 1e-3)

# 18. Noise ceiling point estimate computed
def test_noise_ceiling_point_estimate_computed():
    ceil_path = "results/stage10_5/noise_ceiling_estimates.json"
    assert os.path.exists(ceil_path), f"Missing {ceil_path}"
    with open(ceil_path, 'r') as f:
        data = json.load(f)
    assert len(data['scenarios']) >= 3
    med_scen = [s for s in data['scenarios'] if "Median Noise" in s['Noise_Scenario']][0]
    assert med_scen['Ceiling_K=1'] >= 0.95

# 19. Noise ceiling bootstrap CI computed
def test_noise_ceiling_bootstrap_ci_computed():
    boot_path = "results/stage10_5/noise_ceiling_bootstrap.json"
    assert os.path.exists(boot_path), f"Missing {boot_path}"
    with open(boot_path, 'r') as f:
        data = json.load(f)
    assert data['n_bootstrap'] >= 1000
    ci_med = data['median_noise_variance']['ci_95']
    assert ci_med[0] < ci_med[1]
    ci_r2 = data['median_noise_r2_ceiling_single_obs']['ci_95']
    assert ci_r2[0] < ci_r2[1]

# 20. Anti-bluff Statement 1 evaluated
def test_anti_bluff_statement_1_evaluated():
    dec_path = "results/stage10_5/stage10_5_decision.json"
    with open(dec_path, 'r') as f:
        data = json.load(f)
    s1 = data['anti_bluff']['statement_1_r2_090_impossible']
    assert s1['verdict'] == "NOT SUPPORTED"

# 21. Anti-bluff Statement 2 evaluated
def test_anti_bluff_statement_2_evaluated():
    dec_path = "results/stage10_5/stage10_5_decision.json"
    with open(dec_path, 'r') as f:
        data = json.load(f)
    s2 = data['anti_bluff']['statement_2_ceiling_070']
    assert s2['verdict'] == "PARTIALLY SUPPORTED"

# 22. Anti-bluff Statement 3 evaluated
def test_anti_bluff_statement_3_evaluated():
    dec_path = "results/stage10_5/stage10_5_decision.json"
    with open(dec_path, 'r') as f:
        data = json.load(f)
    s3 = data['anti_bluff']['statement_3_noise_066']
    assert s3['verdict'] == "PARTIALLY SUPPORTED"

# 23. Anti-bluff Statement 4 evaluated
def test_anti_bluff_statement_4_evaluated():
    dec_path = "results/stage10_5/stage10_5_decision.json"
    with open(dec_path, 'r') as f:
        data = json.load(f)
    s4 = data['anti_bluff']['statement_4_perfect_physics_bound']
    assert s4['verdict'] == "NOT SUPPORTED"

# 24. Next-stage decision rendered
def test_next_stage_decision_rendered():
    dec_path = "results/stage10_5/stage10_5_decision.json"
    with open(dec_path, 'r') as f:
        data = json.load(f)
    assert data['decision'] == "C — HYBRID"
    assert len(data['justification']) > 50

# 25. All diagnostic figures generated
def test_all_diagnostic_figures_generated():
    fig_dir = "results/stage10_5/figures"
    assert os.path.exists(fig_dir)
    req_figs = [
        "fig1_repeated_measurement_sd_distribution.png",
        "fig2_within_vs_cross_source_variance.png",
        "fig3_variance_vs_abs_ddg.png",
        "fig4_replicate_count_distribution.png",
        "fig5_observed_vs_consensus_target.png",
        "fig6_variance_component_decomposition.png",
        "fig7_reliability_ratio_bootstrap.png",
        "fig8_estimated_r2_ceilings_ci.png",
    ]
    for fig_name in req_figs:
        fig_path = os.path.join(fig_dir, fig_name)
        assert os.path.exists(fig_path), f"Missing figure {fig_name}"
        assert os.path.getsize(fig_path) > 10000, f"Figure {fig_name} is suspiciously small: {os.path.getsize(fig_path)} bytes"
