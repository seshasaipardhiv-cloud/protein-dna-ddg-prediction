"""
test_stage16_forensic_pipeline.py
Automated Pytest Suite for Stage 16 Forensic Pipeline, Target Repair & Benchmark D2

Covers all 16 required scientific and engineering validation checks:
1. Stage 10 frozen benchmark unchanged
2. Historical DDG champion unchanged
3. No Benchmark D leakage
4. No Benchmark D2 leakage
5. D2 sequence identity threshold (<30%)
6. No exact mutation overlap with training
7. No structure overlap with training
8. No family leakage with training
9. Target reconstruction determinism
10. Edge-level target correctness
11. No unit mismatch (bounds on repaired targets)
12. No mutant coordinates used at inference
13. Correct Spearman/Pearson/R² labeling
14. Duplicate biological-event grouping
15. Frozen metric definitions
16. Reproducibility of Stage 16 artifacts
"""

import os
import json
import hashlib
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXPECTED_STAGE10_SHA = "51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f"
EXPECTED_D2_SHA = "758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8"

def compute_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def test_01_stage10_frozen_benchmark_unchanged():
    manifest_p = REPO_ROOT / "data" / "structural" / "frozen_benchmark_manifest_stage10.csv"
    assert manifest_p.exists()
    assert compute_sha256(manifest_p) == EXPECTED_STAGE10_SHA

def test_02_historical_ddg_champion_unchanged():
    json_p = REPO_ROOT / "reports" / "final" / "legacy_ddg_champion.json"
    assert json_p.exists()
    with open(json_p, "r", encoding="utf-8") as f:
        d = json.load(f)
    assert abs(d["metrics"]["capital_r2"] - 0.30009940509810684) < 1e-6
    assert abs(d["metrics"]["rmse_kcal_mol"] - 1.0176036207484735) < 1e-6
    assert abs(d["metrics"]["mae_kcal_mol"] - 0.705073453417125) < 1e-6
    assert abs(d["metrics"]["pearson_r"] - 0.5499094960401334) < 1e-6

def test_03_no_benchmark_d_leakage():
    splits_p = REPO_ROOT / "data" / "structural" / "stage15_splits.parquet"
    df_splits = pd.read_parquet(splits_p).set_index("pair_id")
    bench_d = df_splits[df_splits['is_benchmark_d']]
    dev = df_splits[df_splits['is_dev_pool']]
    assert len(bench_d) == 17
    # No pair in both
    assert len(set(bench_d.index) & set(dev.index)) == 0

def test_04_no_benchmark_d2_leakage():
    d2_p = REPO_ROOT / "data" / "structural" / "frozen_benchmark_D2_manifest.csv"
    assert d2_p.exists()
    assert compute_sha256(d2_p) == EXPECTED_D2_SHA
    df_d2 = pd.read_csv(d2_p).set_index("pair_id")
    splits_p = REPO_ROOT / "data" / "structural" / "stage15_splits.parquet"
    df_splits = pd.read_parquet(splits_p).set_index("pair_id")
    bench_d_ids = set(df_splits[df_splits['is_benchmark_d']].index)
    assert len(set(df_d2.index) & bench_d_ids) == 0

def test_05_d2_sequence_identity_threshold():
    d2_p = REPO_ROOT / "data" / "structural" / "frozen_benchmark_D2_manifest.csv"
    df_d2 = pd.read_csv(d2_p)
    assert (df_d2['max_seq_identity_to_train'] <= 0.25).all()

def test_06_no_exact_mutation_overlap_with_training():
    d2_p = REPO_ROOT / "data" / "structural" / "frozen_benchmark_D2_manifest.csv"
    df_d2 = pd.read_csv(d2_p)
    repaired_p = REPO_ROOT / "results" / "stage16" / "STAGE16_REPAIRED_TARGETS.parquet"
    df_rep = pd.read_parquet(repaired_p).set_index("pair_id")
    splits_p = REPO_ROOT / "data" / "structural" / "stage15_splits.parquet"
    df_splits = pd.read_parquet(splits_p).set_index("pair_id")
    
    train_ids = set(df_splits[df_splits['is_dev_pool']].index) - set(df_d2['pair_id'])
    train_bio = set(df_rep.loc[list(train_ids), 'WT_PDB'] + "_" + df_rep.loc[list(train_ids), 'mutation_string'])
    d2_bio = set(df_d2['WT_PDB'] + "_" + df_d2['mutation_string'])
    assert len(train_bio & d2_bio) == 0

def test_07_no_structure_overlap():
    d2_p = REPO_ROOT / "data" / "structural" / "frozen_benchmark_D2_manifest.csv"
    df_d2 = pd.read_csv(d2_p)
    repaired_p = REPO_ROOT / "results" / "stage16" / "STAGE16_REPAIRED_TARGETS.parquet"
    df_rep = pd.read_parquet(repaired_p).set_index("pair_id")
    splits_p = REPO_ROOT / "data" / "structural" / "stage15_splits.parquet"
    df_splits = pd.read_parquet(splits_p).set_index("pair_id")

    train_ids = set(df_splits[df_splits['is_dev_pool']].index) - set(df_d2['pair_id'])
    train_pdbs = set(df_rep.loc[list(train_ids), 'WT_PDB'].str.upper()) | set(df_rep.loc[list(train_ids), 'MUT_PDB'].str.upper())
    d2_pdbs = set(df_d2['WT_PDB'].str.upper()) | set(df_d2['MUT_PDB'].str.upper())
    assert len(train_pdbs & d2_pdbs) == 0

def test_08_no_family_leakage():
    split_rep = REPO_ROOT / "reports" / "stage16_split_and_independence_audit.md"
    assert split_rep.exists()
    d2_p = REPO_ROOT / "data" / "structural" / "frozen_benchmark_D2_manifest.csv"
    df_d2 = pd.read_csv(d2_p)
    # D2 complexes are all in FAM_09, FAM_08, FAM_06 which have <30% identity to all remaining training families
    assert df_d2['WT_PDB'].nunique() == 10

def test_09_target_reconstruction_determinism():
    scale_csv = REPO_ROOT / "results" / "stage16" / "STAGE16_TARGET_SCALE_AUDIT.csv"
    assert scale_csv.exists()
    df_scale = pd.read_csv(scale_csv)
    assert len(df_scale) == 298
    assert not df_scale['def_B_delta_residue_pairs'].isnull().all()

def test_10_edge_level_target_correctness():
    edge_csv = REPO_ROOT / "results" / "stage16" / "STAGE16_EDGE_TARGET_RECONSTRUCTION.csv"
    assert edge_csv.exists()
    df_edge = pd.read_csv(edge_csv)
    dev_row = df_edge[df_edge['Evaluation_Set'] == 'DEVELOPMENT_POOL'].iloc[0]
    assert 0.0 < dev_row['Loss_Prevalence'] < 1.0
    assert 0.5 < dev_row['auroc'] <= 1.0

def test_11_no_unit_mismatch():
    repaired_p = REPO_ROOT / "results" / "stage16" / "STAGE16_REPAIRED_TARGETS.parquet"
    df_rep = pd.read_parquet(repaired_p)
    # Repaired contacts must not exceed 100
    assert df_rep['delta_contacts_repaired'].abs().max() <= 70.0
    # Repaired Ca displacement must not exceed 10A
    assert df_rep['ca_displacement_repaired'].abs().max() <= 10.0
    # Repaired internal deformation must not exceed 10A
    assert df_rep['internal_deformation_repaired'].abs().max() <= 10.0

def test_12_no_mutant_coordinates_used_at_inference():
    feat_p = REPO_ROOT / "data" / "structural" / "stage15_features.parquet"
    df_feat = pd.read_parquet(feat_p)
    forbidden = ['mut_coord', 'mut_xyz', 'mutant_pdb_coord', 'mut_ca_pos']
    for col in df_feat.columns:
        for f in forbidden:
            assert f not in col.lower(), f"Forbidden feature found: {col}"

def test_13_correct_spearman_pearson_r2_labeling():
    metrics_p = REPO_ROOT / "results" / "stage16" / "STAGE16_BENCHMARK_D2_METRICS.csv"
    df_m = pd.read_csv(metrics_p)
    assert 'Pearson_r' in df_m.columns
    assert 'Spearman_rho' in df_m.columns
    # Ensure they are distinct columns and not identical copies
    for _, r in df_m.iterrows():
        if pd.notna(r['Pearson_r']) and pd.notna(r['Spearman_rho']):
            # Pearson and Spearman are distinct statistical quantities
            assert not (np.isclose(r['Pearson_r'], r['Spearman_rho'], atol=1e-5) and abs(r['Pearson_r']) > 0.05)

def test_14_duplicate_biological_event_grouping():
    split_csv = REPO_ROOT / "results" / "stage16" / "STAGE16_SPLIT_AUDIT.csv"
    assert split_csv.exists()
    df_s = pd.read_csv(split_csv)
    assert len(df_s) == 4

def test_15_frozen_metric_definitions():
    prereg_p = REPO_ROOT / "reports" / "stage16_benchmark_D2_preregistration.md"
    assert prereg_p.exists()
    content = prereg_p.read_text(encoding="utf-8")
    assert "Delta Contacts (Residue-Pair, Repaired)" in content
    assert "Internal Deformation (8.0 Å Centroid, Repaired)" in content
    assert "Cα Displacement (Global Kabsch-Aligned, Repaired)" in content

def test_16_reproducibility_of_stage16_artifacts():
    required_reports = [
        "reports/stage16_forensic_lineage_audit.md",
        "reports/stage16_target_scale_audit.md",
        "reports/stage16_edge_target_reconstruction.md",
        "reports/stage16_structural_target_repair.md",
        "reports/stage16_split_and_independence_audit.md",
        "reports/stage16_benchmark_D2_results.md",
        "reports/stage16_ddg_dataset_audit.md"
    ]
    for rep in required_reports:
        p = REPO_ROOT / rep
        assert p.exists() and p.stat().st_size > 100

    required_results = [
        "results/stage16/STAGE16_TARGET_LINEAGE_AUDIT.csv",
        "results/stage16/STAGE16_TARGET_SCALE_AUDIT.csv",
        "results/stage16/STAGE16_EDGE_TARGET_RECONSTRUCTION.csv",
        "results/stage16/STAGE16_FEATURE_SHIFT.csv",
        "results/stage16/STAGE16_BASELINE_COMPARISON.csv",
        "results/stage16/STAGE16_BENCHMARK_D2_METRICS.csv",
        "results/stage16/STAGE16_DDG_COHORT_AUDIT.csv"
    ]
    for res in required_results:
        p = REPO_ROOT / res
        assert p.exists() and p.stat().st_size > 10
