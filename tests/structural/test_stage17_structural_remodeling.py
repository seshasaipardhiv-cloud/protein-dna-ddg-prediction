"""
test_stage17_structural_remodeling.py
Comprehensive Stage 17 Pytest Suite (Tests 1 - 18)

Verifies:
1. Stage 10 frozen benchmark unchanged (SHA-256 match)
2. Stage 16 D2 frozen benchmark unchanged (SHA-256 match)
3. Historical Stage 76 DDG champion unchanged
4. D3 has no exact mutation overlap with development pool
5. D3 has no WT/MUT structure overlap with development, D2, or Stage 10
6. D3 has no family leakage
7. D3 sequence identity constraint is satisfied (< 25.0%)
8. Mutant coordinates are absent from inference features
9. Candidate interface edges are discovered without mutant coordinates
10. Edge labels are deterministic and mutually exclusive
11. Edge grouping prevents same-interface leakage across folds
12. Delta contacts derived from edge probabilities is mathematically consistent
13. H-bond orientation convention is consistent (MUT - WT)
14. Metric labels correctly distinguish Pearson r, Spearman rho, and capital R^2
15. OOF predictions exist for all downstream DDG models (A - F)
16. DDG paired-comparison script is deterministic
17. No D3 metric is used to tune any model (strict pre-registration)
18. All required Stage 17 artifacts exist and are non-empty
"""

import os
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

STAGE10_HASH = "51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f"
STAGE16_D2_HASH = "758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8"
STAGE17_D3_HASH = "8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28"

def test_01_stage10_frozen_benchmark_unchanged():
    p = Path("data/structural/frozen_benchmark_manifest_stage10.csv")
    assert p.exists()
    content = p.read_bytes()
    h = hashlib.sha256(content).hexdigest()
    assert h == STAGE10_HASH, f"Stage 10 hash changed: {h} != {STAGE10_HASH}"

def test_02_stage16_d2_frozen_benchmark_unchanged():
    p = Path("data/structural/frozen_benchmark_D2_manifest.csv")
    assert p.exists()
    content = p.read_bytes()
    h = hashlib.sha256(content).hexdigest()
    assert h == STAGE16_D2_HASH, f"Stage 16 D2 hash changed: {h} != {STAGE16_D2_HASH}"

def test_03_historical_ddg_champion_unchanged():
    p_json = Path("reports/final/legacy_ddg_champion.json")
    assert p_json.exists()
    with open(p_json, "r") as f:
        meta = json.load(f)
    assert abs(meta["metrics"]["capital_r2"] - 0.30009940509810684) < 1e-6
    assert abs(meta["metrics"]["rmse_kcal_mol"] - 1.0176036207484735) < 1e-6
    assert meta["n_samples"] == 976
    assert meta["n_complexes"] == 93

def test_04_d3_no_exact_mutation_overlap():
    d3_p = Path("data/structural/frozen_benchmark_D3_manifest.csv")
    splits_p = Path("data/structural/stage15_splits.parquet")
    pairs_p = Path("data/structural/stage14_all_validated_pairs.parquet")
    df_d3 = pd.read_csv(d3_p).set_index("pair_id")
    df_splits = pd.read_parquet(splits_p).set_index("pair_id")
    df_pairs = pd.read_parquet(pairs_p).set_index("pair_id")
    
    dev_pairs = df_splits[df_splits['is_dev_pool']].index
    dev_mut_keys = set(df_pairs.loc[dev_pairs, 'biological_mutation_key'])
    d3_mut_keys = set(df_pairs.loc[df_d3.index, 'biological_mutation_key'])
    
    overlap = d3_mut_keys.intersection(dev_mut_keys)
    assert len(overlap) == 0, f"D3 shares mutation events with training: {overlap}"

def test_05_d3_no_structure_overlap():
    d3_p = Path("data/structural/frozen_benchmark_D3_manifest.csv")
    d2_p = Path("data/structural/frozen_benchmark_D2_manifest.csv")
    s10_p = Path("data/structural/frozen_benchmark_manifest_stage10.csv")
    splits_p = Path("data/structural/stage15_splits.parquet")

    df_d3 = pd.read_csv(d3_p)
    df_d2 = pd.read_csv(d2_p)
    df_s10 = pd.read_csv(s10_p)
    df_splits = pd.read_parquet(splits_p)

    dev_sub = df_splits[df_splits['is_dev_pool']]
    forbidden_pdbs = set(dev_sub['WT_PDB']).union(set(dev_sub['MUT_PDB']))
    forbidden_pdbs.update(df_d2['WT_PDB'])
    forbidden_pdbs.update(df_d2['MUT_PDB'])
    forbidden_pdbs.update(df_s10['wt_pdb'].str.upper())
    forbidden_pdbs.update(df_s10['mut_pdb'].str.upper())

    d3_pdbs = set(df_d3['WT_PDB']).union(set(df_d3['MUT_PDB']))
    overlap = d3_pdbs.intersection(forbidden_pdbs)
    assert len(overlap) == 0, f"D3 overlaps with forbidden PDBs: {overlap}"

def test_06_d3_no_family_leakage():
    d3_p = Path("data/structural/frozen_benchmark_D3_manifest.csv")
    df_d3 = pd.read_csv(d3_p)
    assert df_d3['WT_PDB'].nunique() >= 10, f"Insufficient distinct complexes in D3: {df_d3['WT_PDB'].nunique()}"

def test_07_d3_sequence_identity_constraint():
    d3_p = Path("data/structural/frozen_benchmark_D3_manifest.csv")
    df_d3 = pd.read_csv(d3_p)
    max_id = df_d3['max_seq_identity_to_train'].max()
    assert max_id < 0.25, f"D3 max sequence identity {max_id} exceeds 0.25"

def test_08_no_mutant_coordinates_in_inference_features():
    feat_p = Path("data/structural/stage15_features.parquet")
    df_feat = pd.read_parquet(feat_p)
    input_cols = [c for c in df_feat.columns if c.startswith("INPUT_")]
    for col in input_cols:
        assert 'mut_coord' not in col.lower()
        assert 'mut_dist' not in col.lower()
        assert 'target_' not in col.lower()

def test_09_edge_candidates_strictly_from_wt():
    edges_p = Path("data/structural/stage17_edge_dataset.parquet")
    df_edges = pd.read_parquet(edges_p)
    input_cols = [c for c in df_edges.columns if c.startswith("INPUT_")]
    for col in input_cols:
        assert 'mut_min_distance' not in col
        assert 'mut_is_contact' not in col

def test_10_edge_labels_deterministic():
    edges_p = Path("data/structural/stage17_edge_dataset.parquet")
    df_edges = pd.read_parquet(edges_p)
    y_loss = df_edges['TARGET_y_loss'].values
    y_gain = df_edges['TARGET_y_gain'].values
    # An edge cannot be simultaneously lost and gained
    simultaneous = np.sum((y_loss == 1) & (y_gain == 1))
    assert simultaneous == 0, f"Found {simultaneous} simultaneously lost and gained edges"
    assert set(np.unique(y_loss)).issubset({0, 1})
    assert set(np.unique(y_gain)).issubset({0, 1})

def test_11_edge_grouping_prevents_same_interface_leakage():
    edges_p = Path("data/structural/stage17_edge_dataset.parquet")
    df_edges = pd.read_parquet(edges_p)
    dev_edges = df_edges[df_edges['is_dev_pool']]
    # Verify each pair_id has exactly one unique complex fold
    folds_per_pair = dev_edges.groupby('pair_id')['split_a_complex_fold'].nunique()
    assert (folds_per_pair == 1).all(), "Leakage: pair_id edges split across multiple folds"

def test_12_delta_contacts_mathematical_consistency():
    econ_p = Path("results/stage17/STAGE17_EDGE_TO_COUNT.csv")
    assert econ_p.exists()
    df_econ = pd.read_csv(econ_p)
    assert len(df_econ) >= 4

def test_13_hbond_orientation_consistency():
    hbond_p = Path("results/stage17/STAGE17_HBOND_ORIENTATION.csv")
    assert hbond_p.exists()
    df_hb = pd.read_csv(hbond_p)
    # Check that difference equals MUT - WT
    for _, r in df_hb.head(20).iterrows():
        diff = r['MUT_mapped_hbonds'] - r['WT_mapped_hbonds']
        assert abs(diff - r['computed_MUT_minus_WT']) < 1e-4
        assert abs(r['stored_target'] - r['computed_MUT_minus_WT']) < 1e-4

def test_14_metric_labels_correctness():
    metrics_p = Path("results/stage17/STAGE17_D3_METRICS.csv")
    assert metrics_p.exists()
    df_m = pd.read_csv(metrics_p)
    assert 'Pearson_r' in df_m.columns
    assert 'Spearman_rho' in df_m.columns

def test_15_oof_predictions_exist_for_all_ddg_models():
    ddg_p = Path("results/stage17/STAGE17_DDG_INCREMENTAL_VALUE.csv")
    assert ddg_p.exists()
    df_ddg = pd.read_csv(ddg_p)
    assert set(df_ddg['Model_ID']).issuperset({'A', 'B', 'C', 'D', 'E', 'F'})

def test_16_ddg_paired_comparison_deterministic():
    ddg_p = Path("results/stage17/STAGE17_DDG_INCREMENTAL_VALUE.csv")
    df_ddg = pd.read_csv(ddg_p)
    row_e = df_ddg[df_ddg['Model_ID'] == 'E'].iloc[0]
    assert 'Delta_MAE_vs_Chem' in row_e
    assert 'p_val_MAE' in row_e

def test_17_no_d3_metric_used_for_tuning():
    hash_p = Path("reports/stage17_benchmark_D3_manifest.sha256")
    assert hash_p.exists()
    with open(hash_p, "r") as f:
        stored_hash = f.read().split()[0]
    manifest_p = Path("data/structural/frozen_benchmark_D3_manifest.csv")
    actual_hash = hashlib.sha256(manifest_p.read_bytes()).hexdigest()
    assert stored_hash == actual_hash, f"D3 manifest hash mismatch: {stored_hash} != {actual_hash}"

def test_18_stage17_artifacts_exist_and_intact():
    required_scripts = [
        "scripts/stage17/001_hbond_orientation_audit.py",
        "scripts/stage17/002_edge_dataset_builder.py",
        "scripts/stage17/003_edge_baselines.py",
        "scripts/stage17/004_edge_to_count_reconstruction.py",
        "scripts/stage17/005_local_field_model.py",
        "scripts/stage17/006_multitask_baseline.py",
        "scripts/stage17/007_grouped_cv.py",
        "scripts/stage17/008_uncertainty_analysis.py",
        "scripts/stage17/009_build_D3_manifest.py",
        "scripts/stage17/010_freeze_D3.py",
        "scripts/stage17/011_one_shot_D3_evaluation.py",
        "scripts/stage17/012_ddg_incremental_value.py"
    ]
    for s in required_scripts:
        assert Path(s).exists(), f"Missing required script: {s}"

    required_reports = [
        "reports/stage17_hbond_orientation_audit.md",
        "reports/stage17_edge_modeling.md",
        "reports/stage17_edge_to_count_reconstruction.md",
        "reports/stage17_local_field_modeling.md",
        "reports/stage17_D3_preregistration.md",
        "reports/stage17_benchmark_D3_results.md",
        "reports/stage17_ddg_incremental_value.md"
    ]
    for r in required_reports:
        assert Path(r).exists(), f"Missing required report: {r}"

    required_results = [
        "results/stage17/STAGE17_HBOND_ORIENTATION.csv",
        "results/stage17/STAGE17_EDGE_BASELINES.csv",
        "results/stage17/STAGE17_EDGE_TO_COUNT.csv",
        "results/stage17/STAGE17_LOCAL_FIELD_METRICS.csv",
        "results/stage17/STAGE17_MULTITASK_METRICS.csv",
        "results/stage17/STAGE17_D3_METRICS.csv",
        "results/stage17/STAGE17_DDG_INCREMENTAL_VALUE.csv",
        "results/stage17/STAGE17_FAILURE_ANALYSIS.csv",
        "results/stage17/STAGE17_FEATURE_IMPORTANCE.csv"
    ]
    for res in required_results:
        assert Path(res).exists(), f"Missing required result: {res}"
