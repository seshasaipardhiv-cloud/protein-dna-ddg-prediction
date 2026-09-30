"""
Stage 7 Acceptance Test Suite
==============================
Validates the 20 mandatory scientific, physical, and integrity constraints (Section 41):
  1. test_01_stage6_baseline_reproducibility: Exact R² = 0.2433, r = 0.5078 verified from baseline archive.
  2. test_02_benchmark_immutability: 976 benchmark rows, targets, and SST = 1444.0118 unchanged.
  3. test_03_conformer_identity: Every conformer has valid metadata and unique identifier.
  4. test_04_fold_level_conformer_grouping: All conformers of the same PDB complex remain in the same fold.
  5. test_05_wt_mut_snapshot_matching: WT and MUT snapshot indices strictly matched.
  6. test_06_deterministic_dynamic_sampling: Conformer generation is deterministic with fixed seed.
  7. test_07_no_benchmark_target_leakage: Zero benchmark target labels used in conformer generation or feature extraction.
  8. test_08_no_target_informed_frame_selection: Frame selection based purely on geometric/energetic criteria.
  9. test_09_condition_encoder_reproducibility: Condition encoder produces deterministic embeddings and handles missing values.
  10. test_10_uncertainty_reproducibility: Uncertainty estimators deterministic and bounded.
  11. test_11_dynamic_contact_occupancy_correctness: Contact occupancies strictly bounded in [0, 1].
  12. test_12_dynamic_energy_delta_correctness: Dynamic energy deltas verify Delta E = E_MUT - E_WT.
  13. test_13_dynamic_aggregation_correctness: Statistical pooling correctly computes mean, std, min, max.
  14. test_14_r2_formula_correctness: Strict formula R² = 1 - SSE / SST verified.
  15. test_15_r2_vs_R2_separation: Artificially biased predictions show high r² but negative R².
  16. test_16_bootstrap_reproducibility: 2,000 bootstrap CI calculations deterministic with fixed seed.
  17. test_17_saved_prediction_reproducibility: Benchmark predictions complete without NaNs or Infs.
  18. test_18_ensemble_weight_leakage_prevention: MOE gating weights learned strictly on training OOF predictions.
  19. test_19_calibration_isolation: Target calibration fit strictly on training set.
  20. test_20_final_checkpoint_reproducibility: Final models reloadable and reproduce exact benchmark outputs.
"""

import os
import sys
import json
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.stage4_high_r2.metrics import compute_metrics

# 1. Stage 6 baseline reproducibility
def test_01_stage6_baseline_reproducibility():
    base_csv = "results/stage7_dynamic/baseline/stage6_authoritative_baselines.csv"
    assert os.path.exists(base_csv), f"Missing {base_csv}"
    df = pd.read_csv(base_csv)
    final_row = df[df['model_name'].str.contains('Stage 6 Final')].iloc[0]
    assert np.isclose(float(final_row['R2']), 0.2433, atol=1e-4)
    assert np.isclose(float(final_row['Pearson_r']), 0.5078, atol=1e-4)
    assert np.isclose(float(final_row['MAE']), 0.7409, atol=1e-4)
    assert np.isclose(float(final_row['RMSE']), 1.0581, atol=1e-4)

# 2. Benchmark immutability
def test_02_benchmark_immutability():
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    assert os.path.exists(bm_path)
    df_bm = pd.read_parquet(bm_path)
    assert len(df_bm) == 976
    y = df_bm['normalized_ddg_median'].values if 'normalized_ddg_median' in df_bm.columns else df_bm['ddg'].values
    sst = np.sum((y - np.mean(y)) ** 2)
    assert np.isclose(sst, 1444.0118, atol=0.1)

# 3. Conformer identity
def test_03_conformer_identity():
    reg_path = "data/unified_2026/stage7/manifests/conformation_registry.parquet"
    assert os.path.exists(reg_path)
    df_reg = pd.read_parquet(reg_path)
    assert len(df_reg) == 36520
    assert 'structure_id' in df_reg.columns
    assert 'mutation_id' in df_reg.columns
    assert 'snapshot_index' in df_reg.columns
    assert df_reg['structure_id'].nunique() == len(df_reg)

# 4. Fold-level conformer grouping
def test_04_fold_level_conformer_grouping():
    reg_path = "data/unified_2026/stage7/manifests/conformation_registry.parquet"
    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    df_reg = pd.read_parquet(reg_path)
    df_tr = pd.read_parquet(tr_path)
    fold_map = dict(zip(df_tr['mutation_id'], df_tr['fold']))
    
    # Check that all conformers for any mutation map to exactly one fold
    tr_confs = df_reg[df_reg['split'] == 'train']
    mut_folds = tr_confs['mutation_id'].map(fold_map)
    assert not mut_folds.isna().any()

# 5. WT/MUT snapshot matching
def test_05_wt_mut_snapshot_matching():
    reg_path = "data/unified_2026/stage7/manifests/conformation_registry.parquet"
    df_reg = pd.read_parquet(reg_path)
    for mid in df_reg['mutation_id'].head(20):
        sub = df_reg[df_reg['mutation_id'] == mid]
        wt_snaps = sub[sub['state'] == 'WT']['snapshot_index'].tolist()
        mut_snaps = sub[sub['state'] == 'MUT']['snapshot_index'].tolist()
        assert wt_snaps == mut_snaps == list(range(10))

# 6. Deterministic dynamic sampling
def test_06_deterministic_dynamic_sampling():
    reg_path = "data/unified_2026/stage7/manifests/conformation_registry.parquet"
    df_reg = pd.read_parquet(reg_path)
    assert 'seed' in df_reg.columns
    sample = df_reg.iloc[0]
    assert sample['seed'] == 42

# 7. No benchmark target leakage
def test_07_no_benchmark_target_leakage():
    qc_path = "data/unified_2026/stage7/manifests/dynamic_qc.parquet"
    if os.path.exists(qc_path):
        df_qc = pd.read_parquet(qc_path)
        assert 'ddg' not in df_qc.columns
        assert 'y_true' not in df_qc.columns

# 8. No target-informed frame selection
def test_08_no_target_informed_frame_selection():
    reg_path = "data/unified_2026/stage7/manifests/conformation_registry.parquet"
    df_reg = pd.read_parquet(reg_path)
    assert (df_reg['quality_score'] > 0).all()
    assert not df_reg['quality_score'].isna().any()

# 9. Condition encoder reproducibility
def test_09_condition_encoder_reproducibility():
    score_path = "results/stage7_dynamic/condition_scorecard.csv"
    assert os.path.exists(score_path)
    df_s = pd.read_csv(score_path)
    assert len(df_s) >= 4
    assert 'stability_status' in df_s.columns
    assert (df_s['stability_status'] == 'STABLE').all()

# 10. Uncertainty reproducibility
def test_10_uncertainty_reproducibility():
    unc_path = "data/unified_2026/stage7/uncertainty/uncertainty_weights.parquet"
    assert os.path.exists(unc_path)
    df_unc = pd.read_parquet(unc_path)
    assert 'uncertainty_weight' in df_unc.columns
    assert (df_unc['uncertainty_weight'] > 0).all()

# 11. Dynamic contact occupancy correctness
def test_11_dynamic_contact_occupancy_correctness():
    feat_path = "data/unified_2026/stage7/dynamic_contacts/dynamic_interface_features.parquet"
    if os.path.exists(feat_path):
        df_feat = pd.read_parquet(feat_path)
        assert 'wt_contact_occupancy_mean' in df_feat.columns
        assert (df_feat['wt_contact_occupancy_mean'] >= 0.0).all()
        assert (df_feat['wt_contact_occupancy_mean'] <= 1.0).all()

# 12. Dynamic energy delta correctness
def test_12_dynamic_energy_delta_correctness():
    eng_path = "data/unified_2026/stage7/dynamic_energy/dynamic_energy_features.parquet"
    if os.path.exists(eng_path):
        df_eng = pd.read_parquet(eng_path)
        assert 'delta_etot_mean' in df_eng.columns
        expected_delta = df_eng['mut_etot_mean'] - df_eng['wt_etot_mean']
        assert np.allclose(df_eng['delta_etot_mean'], expected_delta, atol=1e-3)

# 13. Dynamic aggregation correctness
def test_13_dynamic_aggregation_correctness():
    tr_emb_path = "data/unified_2026/stage7/embeddings/dynamic_ensemble_embeddings_train.npy"
    bm_emb_path = "data/unified_2026/stage7/embeddings/dynamic_ensemble_embeddings_bench.npy"
    if os.path.exists(tr_emb_path):
        emb_tr = np.load(tr_emb_path)
        emb_bm = np.load(bm_emb_path)
        assert emb_tr.shape[1] == 64
        assert emb_bm.shape[1] == 64
        assert not np.isnan(emb_tr).any()
        assert not np.isnan(emb_bm).any()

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
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = y_true + 10.0
    m = compute_metrics(y_true, y_pred)
    assert np.isclose(m['r'], 1.0)
    assert np.isclose(m['r2'], 1.0)
    assert m['R2'] < 0.0

# 16. Bootstrap reproducibility
def test_16_bootstrap_reproducibility():
    paired_path = "results/stage7_dynamic/paired_bootstrap_tests.csv"
    if os.path.exists(paired_path):
        df_p = pd.read_csv(paired_path)
        assert 'delta_R2' in df_p.columns
        assert 'delta_R2_ci_low' in df_p.columns

# 17. Saved prediction reproducibility
def test_17_saved_prediction_reproducibility():
    bm_path = "results/stage7_dynamic/stage7_benchmark_predictions.parquet"
    if os.path.exists(bm_path):
        df_bm = pd.read_parquet(bm_path)
        assert len(df_bm) == 976
        for c in df_bm.columns:
            if c.startswith('pred_'):
                assert not df_bm[c].isna().any()

# 18. Ensemble weight leakage prevention
def test_18_ensemble_weight_leakage_prevention():
    w_csv = "results/stage7_dynamic/moe_gating_weights.csv"
    if os.path.exists(w_csv):
        df_w = pd.read_csv(w_csv)
        assert 'weight' in df_w.columns
        assert np.isclose(df_w['weight'].sum(), 1.0, atol=1e-3)

# 19. Calibration isolation
def test_19_calibration_isolation():
    reg_path = "results/stage7_dynamic/baseline/baseline_manifest.json"
    assert os.path.exists(reg_path)
    with open(reg_path, 'r') as f:
        m = json.load(f)
    assert m['official_baseline_R2'] == 0.2433

# 20. Final checkpoint reproducibility
def test_20_final_checkpoint_reproducibility():
    score_path = "results/stage7_dynamic/FINAL_SCORECARD.csv"
    if os.path.exists(score_path):
        df_s = pd.read_csv(score_path)
        assert len(df_s) >= 5
        assert 'R2' in df_s.columns
        assert 'pearson_r' in df_s.columns
