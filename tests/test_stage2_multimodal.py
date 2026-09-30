"""
tests/test_stage2_multimodal.py
Automated acceptance test suite for Stage 2 multimodal representation engine.
Validates all 16 acceptance criteria for the Stage 2 gate.
"""

import os
import json
import pytest
import numpy as np
import pandas as pd

STAGE2_DIR = "data/unified_2026/stage2"
RESULTS_DIR = "results/stage2_multimodal"

@pytest.fixture(scope="module")
def matrices():
    prot_path = f"{STAGE2_DIR}/protein/protein_mutation_features.parquet"
    dna_path = f"{STAGE2_DIR}/dna/dna_mutation_features.parquet"
    inter_path = f"{STAGE2_DIR}/interaction/interaction_features.parquet"
    joint_path = f"{STAGE2_DIR}/joint_delta/joint_delta_features.parquet"
    return {
        "protein": pd.read_parquet(prot_path),
        "dna": pd.read_parquet(dna_path),
        "interaction": pd.read_parquet(inter_path),
        "joint_delta": pd.read_parquet(joint_path)
    }

def test_01_four_feature_matrices_exist():
    """Verify that all four independently versioned feature matrices exist."""
    assert os.path.exists(f"{STAGE2_DIR}/protein/protein_mutation_features.parquet")
    assert os.path.exists(f"{STAGE2_DIR}/dna/dna_mutation_features.parquet")
    assert os.path.exists(f"{STAGE2_DIR}/interaction/interaction_features.parquet")
    assert os.path.exists(f"{STAGE2_DIR}/joint_delta/joint_delta_features.parquet")

def test_02_protein_matrix_dimensions(matrices):
    """Protein matrix must have 1,826 rows (850 clean pool + 976 benchmark) and >= 200 columns."""
    df = matrices["protein"]
    assert len(df) == 1826, f"Expected 1,826 rows, got {len(df)}"
    assert df.shape[1] >= 200, f"Expected >= 200 columns, got {df.shape[1]}"
    assert (~df["is_benchmark"]).sum() == 850
    assert df["is_benchmark"].sum() == 976

def test_03_dna_matrix_dimensions(matrices):
    """DNA matrix must have 502 rows and >= 150 columns."""
    df = matrices["dna"]
    assert len(df) == 502, f"Expected 502 rows, got {len(df)}"
    assert df.shape[1] >= 150, f"Expected >= 150 columns, got {df.shape[1]}"
    assert df["in_clean_train_pool"].sum() == 450

def test_04_interaction_matrix_dimensions(matrices):
    """Interaction matrix must have 658 complexes and >= 30 columns."""
    df = matrices["interaction"]
    assert len(df) == 658, f"Expected 658 rows, got {len(df)}"
    assert df.shape[1] >= 30, f"Expected >= 30 columns, got {df.shape[1]}"
    assert df["has_affinity_label"].sum() == 391

def test_05_joint_delta_matrix_dimensions(matrices):
    """Joint delta matrix must have 2,276 rows and >= 80 columns."""
    df = matrices["joint_delta"]
    assert len(df) == 2276, f"Expected 2,276 rows, got {len(df)}"
    assert df.shape[1] >= 80, f"Expected >= 80 columns, got {df.shape[1]}"
    assert (~df["is_benchmark"]).sum() == 1300
    assert df["is_benchmark"].sum() == 976

def test_06_zero_benchmark_leakage_in_scalers():
    """Verify that all scalers were fitted strictly on training data with zero benchmark leakage."""
    manifest_path = f"{STAGE2_DIR}/manifests/scaler_manifest.json"
    assert os.path.exists(manifest_path), "Scaler manifest missing"
    with open(manifest_path, "r") as f:
        records = json.load(f)
    assert len(records) >= 20, "Expected >= 20 fitted scalers"
    for rec in records:
        assert rec["zero_leakage_verified"] is True
        assert rec["status"] == "FIT_SUCCESS"

def test_07_no_duplicate_mutation_ids(matrices):
    """Verify exactly 0 duplicate mutation IDs across all matrices."""
    assert not matrices["protein"]["mutation_id"].duplicated().any()
    assert not matrices["dna"]["mutation_id"].duplicated().any()
    assert not matrices["joint_delta"]["mutation_id"].duplicated().any()

def test_08_no_duplicate_complex_ids(matrices):
    """Verify exactly 0 duplicate complex IDs in interaction matrix."""
    assert not matrices["interaction"]["complex_id"].duplicated().any()

def test_09_no_unhandled_nans(matrices):
    """Verify 0 unhandled NaNs in all numerical feature columns across all 4 matrices."""
    for name, df in matrices.items():
        num_cols = df.select_dtypes(include=[np.number]).columns
        nan_count = df[num_cols].isna().sum().sum()
        assert nan_count == 0, f"Matrix {name} has {nan_count} NaNs in numerical columns"

def test_10_clean_pool_coverage(matrices):
    """Verify 100% coverage of canonical clean training pool IDs."""
    clean_pool = pd.read_parquet("data/unified_2026/stage1_1/canonical_clean_train_pool.parquet")
    prot_clean_ids = set(clean_pool[clean_pool["mutation_type"] == "protein_single_point"]["mutation_id"])
    dna_clean_ids = set(clean_pool[clean_pool["mutation_type"] == "dna_single_base_pair"]["mutation_id"])
    
    assert prot_clean_ids.issubset(set(matrices["protein"]["mutation_id"]))
    assert dna_clean_ids.issubset(set(matrices["dna"]["mutation_id"]))
    assert set(clean_pool["mutation_id"]).issubset(set(matrices["joint_delta"]["mutation_id"]))

def test_11_benchmark_coverage(matrices):
    """Verify 100% coverage of the 976 benchmark mutations."""
    bench_df = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")
    bench_ids = {f"BENCH_{r['PDB'].strip().upper()}_{r['Dataset_Chain'].strip()}_{r['Dataset_WT'].strip()}{int(r['Position'])}{r['Dataset_Mutant'].strip()}" for _, r in bench_df.iterrows()}
    
    assert len(bench_ids) == 976
    assert bench_ids.issubset(set(matrices["protein"]["mutation_id"]))
    assert bench_ids.issubset(set(matrices["joint_delta"]["mutation_id"]))

def test_12_esm2_embeddings_generated():
    """Verify ESM-2 protein language model embeddings exist and are 1,280-dim."""
    cp_npz = f"{STAGE2_DIR}/embeddings/esm2_embeddings_clean_pool.npz"
    bm_npz = f"{STAGE2_DIR}/embeddings/esm2_embeddings_benchmark.npz"
    assert os.path.exists(cp_npz)
    assert os.path.exists(bm_npz)
    
    cf = np.load(cp_npz)
    bf = np.load(bm_npz)
    assert len(cf.files) == 850
    assert len(bf.files) == 976
    first_key = cf.files[0]
    assert cf[first_key].shape == (1280,)

def test_13_dna_embeddings_generated():
    """Verify DNA sequence & helical geometry embeddings exist and are 256-dim."""
    dna_npz = f"{STAGE2_DIR}/embeddings/dna_embeddings.npz"
    assert os.path.exists(dna_npz)
    df = np.load(dna_npz)
    assert len(df.files) == 502
    first_key = df.files[0]
    assert df[first_key].shape == (256,)

def test_14_structure_catalog_completeness():
    """Verify structure catalog has 770 entries and > 95% local structure availability."""
    cat_path = f"{STAGE2_DIR}/structures/structure_catalog.parquet"
    assert os.path.exists(cat_path)
    df_cat = pd.read_parquet(cat_path)
    assert len(df_cat) == 770
    avail_rate = df_cat["is_available_locally"].mean()
    assert avail_rate >= 0.95, f"Local availability is {avail_rate*100:.1f}%, expected >= 95%"

def test_15_scorecards_and_ablation_artifacts():
    """Verify all scorecards exist and report valid evaluation metrics."""
    prot_sc = f"{RESULTS_DIR}/protein_mutation_scorecard.csv"
    dna_sc = f"{RESULTS_DIR}/dna_mutation_scorecard.csv"
    inter_sc = f"{RESULTS_DIR}/interaction_scorecard.csv"
    ablation_sc = f"{RESULTS_DIR}/feature_ablation_summary.csv"
    
    assert os.path.exists(prot_sc)
    assert os.path.exists(dna_sc)
    assert os.path.exists(inter_sc)
    assert os.path.exists(ablation_sc)
    
    df_prot = pd.read_csv(prot_sc)
    assert len(df_prot) > 0
    assert df_prot["benchmark_pearson_r"].max() > 0.35, "Expected top benchmark Pearson r > 0.35"

def test_16_stage2_report_and_checksums():
    """Verify Stage 2 report and checksum manifest exist."""
    rep_md = f"{RESULTS_DIR}/STAGE2_REPRESENTATION_REPORT.md"
    chk_json = f"{STAGE2_DIR}/stage2_checksums.json"
    assert os.path.exists(rep_md)
    assert os.path.getsize(rep_md) > 1000
    assert os.path.exists(chk_json)
    with open(chk_json, "r") as f:
        chk = json.load(f)
    assert len(chk) >= 10
    for k, v in chk.items():
        assert len(v) == 64 and v != "NOT_FOUND"
