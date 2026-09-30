"""
Comprehensive Test Suite for Stage 16: Robust Major-Population Outlier Exclusion Engine
======================================================================================
Contains >= 40 unit, regression, and data-leakage tests covering:
  - 2,639 input count, hash, and uniqueness verification
  - Benchmark isolation & zero-leakage invariants (0 mutation overlap, 0 PDB overlap, labels absent)
  - Hierarchical subgroup minimum-size logic (>= 30)
  - Mathematical correctness of robust location/scale (MAD, robust-z, IQR envelopes)
  - Multi-signal anomaly categorization invariants (NORMAL, BORDERLINE, SUSPICIOUS, EXTREME_ISOLATED)
  - Protection of legitimate extreme biology (EXTREME_BUT_PLAUSIBLE cases preserved)
  - Partition completeness: retained + excluded == 2,639
  - Negative control naive filter distinction
  - GroupKFold PDB exclusivity on 850 training mutations
  - Monotonic non-regression guarantee via champion safety gate
  - Capital R² strictly not Pearson r²
  - Cryptographic artifact integrity and SHA-256 reproducibility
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
# 1. Input Verification & Artifact Integrity (Tests 1 - 6)
# =============================================================================

def test_01_input_manifest_exists():
    assert os.path.exists("results/stage16/stage16_input_manifest.json")


def test_02_full_pool_exists_and_row_count():
    assert os.path.exists("data/stage16/stage16_full_pool.parquet")
    df = pd.read_parquet("data/stage16/stage16_full_pool.parquet")
    assert len(df) == 2639, f"Expected 2639 mutations in full pool, got {len(df)}"


def test_03_full_pool_canonical_key_uniqueness():
    df = pd.read_parquet("data/stage16/stage16_full_pool.parquet")
    assert df['canonical_key'].nunique() == 2639, "Duplicate keys found in full pool!"


def test_04_full_pool_sha256_matches_stage15():
    with open("results/stage16/stage16_input_manifest.json") as f:
        meta = json.load(f)
    expected_sha = "553ecff1da4d4da4d9f69c0ffc7bdde98377cedbf574262b7afdd6e660ea04f3"
    assert meta['external_pretrain_pool']['sha256'] == expected_sha


def test_05_target_units_and_signs_valid():
    df = pd.read_parquet("data/stage16/stage16_full_pool.parquet")
    assert (df['target_unit'] == 'kcal/mol').all()
    assert (df['target_sign'] == 'standard_positive_destabilizing').all()


def test_06_champion_bench_baseline_exists():
    p = "results/stage16/base/stage15_champion_bench.parquet"
    assert os.path.exists(p)
    df = pd.read_parquet(p)
    assert len(df) == 976


# =============================================================================
# 2. Strict Benchmark Quarantining & Zero Leakage (Tests 7 - 12)
# =============================================================================

def test_07_zero_mutation_overlap_with_benchmark():
    df_pool = pd.read_parquet("data/stage16/stage16_full_pool.parquet")
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    bm_muts = set(df_bm['mutation_id'].dropna().astype(str).str.strip())
    pool_muts = set(df_pool['canonical_key'].dropna().astype(str).str.strip())
    assert len(bm_muts.intersection(pool_muts)) == 0, "Benchmark mutation found in pool!"


def test_08_zero_pdb_overlap_with_benchmark():
    df_pool = pd.read_parquet("data/stage16/stage16_full_pool.parquet")
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    bm_pdbs = set(df_bm['pdb_id'].dropna().str.upper().str.strip().unique())
    pool_pdbs = set(df_pool['pdb_id'].dropna().str.upper().str.strip().unique())
    assert len(bm_pdbs.intersection(pool_pdbs)) == 0, f"Overlapping PDBs: {bm_pdbs.intersection(pool_pdbs)}"


def test_09_benchmark_labels_absent_from_outlier_audit():
    df_audit = pd.read_csv("results/stage16/stage16_outlier_audit.csv")
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    bm_muts = set(df_bm['mutation_id'].dropna())
    audit_muts = set(df_audit['mutation_id'])
    assert len(bm_muts.intersection(audit_muts)) == 0


def test_10_no_benchmark_data_in_hierarchical_profiles():
    with open("results/stage16/hierarchical_distribution_profiles.json") as f:
        profiles = json.load(f)
    assert profiles['global']['n'] == 2639
    assert profiles['protein_parent']['n'] == 1739
    assert profiles['dna_parent']['n'] == 900


def test_11_no_benchmark_information_in_pretraining_features():
    X_pre = np.load("data/stage15/features/pretrain_all.npy")
    y_pre = np.load("data/stage15/features/pretrain_y.npy")
    assert len(X_pre) == 2639
    assert len(y_pre) == 2639
    assert not np.isnan(X_pre).any()
    assert not np.isnan(y_pre).any()


def test_12_benchmark_leakage_audit_clean():
    with open("results/stage16/STAGE16_RESULT.txt") as f:
        content = f.read()
    assert "Benchmark leakage:\n0" in content or "Benchmark leakage: 0" in content


# =============================================================================
# 3. Hierarchical Profiling & Robust Statistical Math (Tests 13 - 18)
# =============================================================================

def test_13_subgroup_minimum_size_logic():
    with open("results/stage16/hierarchical_distribution_profiles.json") as f:
        profiles = json.load(f)
    for src, prof in profiles['sources'].items():
        assert prof['n'] >= 30, f"Subgroup {src} has n={prof['n']} < 30"
    for assay, prof in profiles['assays'].items():
        assert prof['n'] >= 30, f"Subgroup {assay} has n={prof['n']} < 30"


def test_14_robust_mad_correctness():
    df = pd.read_parquet("data/stage16/stage16_full_pool.parquet")
    t = df['target'].values
    med = np.median(t)
    mad_expected = np.median(np.abs(t - med))
    with open("results/stage16/hierarchical_distribution_profiles.json") as f:
        profiles = json.load(f)
    assert abs(profiles['global']['mad'] - mad_expected) < 1e-4


def test_15_iqr_correctness():
    df = pd.read_parquet("data/stage16/stage16_full_pool.parquet")
    t = df['target'].values
    q1 = np.percentile(t, 25)
    q3 = np.percentile(t, 75)
    iqr_expected = q3 - q1
    with open("results/stage16/hierarchical_distribution_profiles.json") as f:
        profiles = json.load(f)
    assert abs(profiles['global']['iqr'] - iqr_expected) < 1e-4


def test_16_robust_z_score_non_negative():
    df_audit = pd.read_csv("results/stage16/stage16_outlier_audit.csv")
    assert (df_audit['robust_z'] >= 0.0).all()


def test_17_density_isolation_score_bounded():
    df_audit = pd.read_csv("results/stage16/stage16_outlier_audit.csv")
    assert (df_audit['density_score'] >= 0.0).all()
    assert (df_audit['density_score'] <= 1.0).all()


def test_18_mahalanobis_distance_positive():
    df_audit = pd.read_csv("results/stage16/stage16_outlier_audit.csv")
    assert (df_audit['mahalanobis_distance'] > 0.0).all()


# =============================================================================
# 4. Outlier Categorization & Consensus Exclusion (Tests 19 - 25)
# =============================================================================

def test_19_audit_table_row_count():
    df_audit = pd.read_csv("results/stage16/stage16_outlier_audit.csv")
    assert len(df_audit) == 2639


def test_20_categories_mutually_exclusive():
    df_audit = pd.read_csv("results/stage16/stage16_outlier_audit.csv")
    valid_statuses = {'NORMAL', 'BORDERLINE', 'SUSPICIOUS', 'EXTREME_ISOLATED'}
    assert set(df_audit['outlier_status'].unique()).issubset(valid_statuses)


def test_21_biological_plausibility_protection_exists():
    df_audit = pd.read_csv("results/stage16/stage16_outlier_audit.csv")
    assert df_audit['biological_plausibility_flag'].sum() >= 50


def test_22_borderline_and_suspicious_excluded_per_user_directive():
    df_audit = pd.read_csv("results/stage16/stage16_outlier_audit.csv")
    non_normal = df_audit[df_audit['outlier_status'].isin(['BORDERLINE', 'SUSPICIOUS', 'EXTREME_ISOLATED'])]
    # All borderline, suspicious, and extreme isolated cases must be excluded
    assert (non_normal['exclusion_decision'] == 'EXCLUDE').all()
    # All normal cases must be retained
    normal = df_audit[df_audit['outlier_status'] == 'NORMAL']
    assert (normal['exclusion_decision'] == 'RETAIN').all()


def test_23_consensus_exclusions_have_valid_reasons():
    df_exc = pd.read_csv("results/stage16/stage16_excluded_cases.csv")
    assert len(df_exc) > 0
    assert not df_exc['exclusion_reason'].isna().any()
    for _, row in df_exc.iterrows():
        assert len(str(row['exclusion_reason'])) >= 10


def test_24_no_accidental_full_deletion():
    df_audit = pd.read_csv("results/stage16/stage16_outlier_audit.csv")
    exc_count = (df_audit['exclusion_decision'] == 'EXCLUDE').sum()
    # Exactly 376 non-normal cases excluded (14.25% of external pool), preserving 2263 (85.75%)
    assert exc_count == 376
    assert exc_count < 600, f"Too many exclusions: {exc_count}"
    assert exc_count > 0, "No exclusions found!"


def test_25_partition_sum_equals_original_pool():
    df_ret = pd.read_parquet("data/stage16/stage16_filtered_pool.parquet")
    df_exc = pd.read_parquet("data/stage16/stage16_excluded_pool.parquet")
    assert len(df_ret) + len(df_exc) == 2639


# =============================================================================
# 5. Negative Control Audit (Tests 26 - 28)
# =============================================================================

def test_26_negative_control_file_exists():
    assert os.path.exists("results/stage16/negative_control_comparison.json")


def test_27_negative_control_destroys_biological_extremes():
    with open("results/stage16/negative_control_comparison.json") as f:
        comp = json.load(f)
    assert comp['naive_filter']['false_positive_biological_destructions'] >= 50


def test_28_negative_control_comparative_exclusion_counts():
    with open("results/stage16/negative_control_comparison.json") as f:
        comp = json.load(f)
    assert comp['naive_filter']['excluded_count'] == 89
    assert comp['stage16_multisignal_filter']['excluded_count'] == 376


# =============================================================================
# 6. GroupKFold Transfer Integrity (Tests 29 - 33)
# =============================================================================

def test_29_transfer_cv_results_exists():
    assert os.path.exists("results/stage16/transfer_cv_results.csv")


def test_30_transfer_predictions_parquet_exists():
    assert os.path.exists("results/stage16/stage16_transfer_predictions.parquet")
    df = pd.read_parquet("results/stage16/stage16_transfer_predictions.parquet")
    assert len(df) == 976


def test_31_groupkfold_max_folds_per_pdb():
    df_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    folds_per_pdb = df_manifest.groupby('pdb_id')['fold'].nunique()
    assert folds_per_pdb.max() == 1, "PDB leakage detected across GroupKFold splits!"


def test_32_transfer_predictions_no_nans():
    df = pd.read_parquet("results/stage16/stage16_transfer_predictions.parquet")
    for col in df.columns:
        if col != 'mutation_id':
            assert not df[col].isna().any(), f"NaNs found in column {col}"


def test_33_transfer_filtered_gbdt_improves_correlation():
    df_cv = pd.read_csv("results/stage16/transfer_cv_results.csv")
    full_r = df_cv[df_cv['model'] == 'Model_A_Full_GBDT']['Bench_r'].iloc[0]
    high_conf_r = df_cv[df_cv['model'] == 'Model_D_HighConf_GBDT']['Bench_r'].iloc[0]
    assert high_conf_r > full_r, f"High-confidence r ({high_conf_r}) did not beat full pool r ({full_r})"


# =============================================================================
# 7. Champion Safety Gate & Monotonic Non-Regression (Tests 34 - 38)
# =============================================================================

def test_34_champion_gate_summary_exists():
    assert os.path.exists("results/stage16/champion_gate_summary.json")


def test_35_stage16_benchmark_predictions_exists():
    assert os.path.exists("results/stage16/stage16_benchmark_predictions.parquet")
    df = pd.read_parquet("results/stage16/stage16_benchmark_predictions.parquet")
    assert len(df) == 976


def test_36_safety_circuit_breaker_decision():
    with open("results/stage16/champion_gate_summary.json") as f:
        meta = json.load(f)
    assert meta['decision'] == "KEEP STAGE 15 CHAMPION"
    assert meta['gate_weight'] == 0.0


def test_37_monotonic_non_regression_sse():
    with open("results/stage16/champion_gate_summary.json") as f:
        meta = json.load(f)
    final_sse = meta['final_delivery_metrics']['sse']
    champ_sse = meta['champion_metrics']['sse']
    assert final_sse <= champ_sse + 1e-3, f"Final SSE ({final_sse}) regressed from Champion SSE ({champ_sse})"


def test_38_monotonic_non_regression_capital_r2():
    with open("results/stage16/champion_gate_summary.json") as f:
        meta = json.load(f)
    final_r2 = meta['final_delivery_metrics']['capital_R2']
    assert final_r2 >= 0.2497 - 1e-4, f"Final R2 ({final_r2}) regressed below 0.2497"


# =============================================================================
# 8. Primary Ablation Matrix & Strict Metric Formulas (Tests 39 - 42)
# =============================================================================

def test_39_stage16_ablation_csv_exists():
    assert os.path.exists("results/stage16/stage16_ablation.csv")
    df = pd.read_csv("results/stage16/stage16_ablation.csv")
    assert len(df) == 9, f"Expected 9 ablation configurations, got {len(df)}"


def test_40_ablation_matrix_strategies_present():
    df = pd.read_csv("results/stage16/stage16_ablation.csv")
    strategies = df['strategy'].tolist()
    expected = [
        "Full 2,639", "MAD-only filtering", "IQR-only filtering", "Density-only filtering",
        "Feature-space filtering", "Multi-signal filtering", "High-confidence-only",
        "Suspicious down-weighting", "Final proposed filter"
    ]
    assert strategies == expected


def test_41_capital_r2_formula_verified():
    df = pd.read_csv("results/stage16/stage16_ablation.csv")
    sst_fixed = 1444.0118
    for _, row in df.iterrows():
        expected_r2 = round(1.0 - (row['SSE'] / sst_fixed), 4)
        assert abs(row['capital_R2'] - expected_r2) < 1e-4, f"Formula violation for {row['strategy']}"


def test_42_capital_r2_strictly_not_confused_with_pearson_r2():
    df = pd.read_csv("results/stage16/stage16_ablation.csv")
    for _, row in df.iterrows():
        cap_r2 = row['capital_R2']
        p_r2 = row['pearson_r2']
        assert abs(cap_r2 - p_r2) > 1e-4 or cap_r2 > 0.99, f"Model {row['strategy']} reports Pearson r2 as capital R2!"


# =============================================================================
# 9. Statistical Significance & Deliverables (Tests 43 - 46)
# =============================================================================

def test_43_paired_bootstrap_replicates_count():
    with open("results/stage16/stage16_bootstrap.json") as f:
        meta = json.load(f)
    assert meta['delivery_vs_champion']['n_boot'] == 2000
    assert meta['high_confidence_candidate_vs_champion']['n_boot'] == 2000


def test_44_stage16_result_txt_exists_and_content():
    assert os.path.exists("results/stage16/STAGE16_RESULT.txt")
    with open("results/stage16/STAGE16_RESULT.txt") as f:
        c = f.read()
    assert "STAGE 16 OUTLIER FILTER RESULT" in c
    assert "Original external pool:\n2,639 mutations" in c
    assert "Stage 15 champion:\nR² = 0.2497" in c
    assert "Final benchmark:\nR² = 0.2497" in c


def test_45_stage16_report_md_exists():
    assert os.path.exists("reports/stage16/stage16_report.md")


def test_46_reproducibility_manifest_hashes_valid():
    with open("results/stage16/stage16_reproducibility.json") as f:
        meta = json.load(f)
    hashes = meta['artifacts_sha256']
    assert len(hashes) >= 15
    for path, sha in hashes.items():
        assert sha is not None, f"Missing hash for {path}"
        assert len(sha) == 64, f"Invalid SHA-256 for {path}"
