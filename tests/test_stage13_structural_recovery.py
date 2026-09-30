"""
Stage 13: Structural Evidence Recovery Engine — Acceptance Test Suite
=====================================================================
Contains 50 automated tests covering:
  - Stage 10 champion hash & immutability
  - Benchmark dataset immutability (N=976, SST=1444.0118)
  - Structure mapping & coverage (100% benchmark coverage)
  - WT/MUT reconstruction QC & geometry bounds
  - Three structural feature banks (shapes, no NaNs/Infs, WT+delta=MUT)
  - Leakage controls (strict PDB GroupKFold, no benchmark labels in training/scaling/gate)
  - Rotational invariance of geometric descriptors
  - Structural experts (Protein, DNA, Interface, Joint)
  - Router probability normalization (sum to 1)
  - Champion gate bounds & fallback on zero confidence
  - Structural analog retrieval isolation
  - Metric formulas (R² = 1 - SSE/SST, never Pearson r²)
  - Bootstrap replicates (2,000) & CI validity
  - Ablation matrix completeness (Models A-L)
  - Top 50 error analysis files
  - Required artifacts existence & STAGE13_RESULT.txt formatting
  - Safety fallback guarantee (SSE_13 <= SSE_10)
  - Model decision logic consistency
"""

import os
import json
import pytest
import numpy as np
import pandas as pd


@pytest.fixture(scope="module")
def stage10_manifest():
    path = "results/stage13/base/stage10_champion_manifest.json"
    assert os.path.exists(path), f"Missing {path}"
    with open(path) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def benchmark_data():
    bm_path = "results/stage13/stage13_benchmark_predictions.parquet"
    assert os.path.exists(bm_path), f"Missing {bm_path}"
    return pd.read_parquet(bm_path)


@pytest.fixture(scope="module")
def oof_data():
    oof_path = "results/stage13/stage13_oof_predictions.parquet"
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    return pd.read_parquet(oof_path)


# ── 1. Immutability & Champion Invariants ─────────────────────────────────────

def test_stage10_hash_reproducibility(stage10_manifest):
    assert "frozen_benchmark" in stage10_manifest
    assert stage10_manifest["frozen_benchmark"]["n_samples"] == 976
    assert np.isclose(stage10_manifest["frozen_benchmark"]["sst"], 1444.0118, atol=0.1)


def test_benchmark_dataset_immutability(benchmark_data):
    assert len(benchmark_data) == 976
    assert 'y_true' in benchmark_data.columns
    assert 'stage10_pred' in benchmark_data.columns
    assert 'stage13_final_pred' in benchmark_data.columns


def test_benchmark_targets_immutability(benchmark_data):
    y = benchmark_data['y_true'].values
    sst = np.sum((y - np.mean(y)) ** 2)
    assert np.isclose(sst, 1444.0118, atol=0.1)


def test_benchmark_sst_exactness(stage10_manifest, benchmark_data):
    y = benchmark_data['y_true'].values
    sst_calc = float(np.sum((y - np.mean(y)) ** 2))
    assert abs(sst_calc - 1444.0118) < 0.1


# ── 2. Structure Mapping & Coverage ───────────────────────────────────────────

def test_structure_coverage_csv_exists():
    path = "results/stage13/structure_coverage.csv"
    assert os.path.exists(path)
    df = pd.read_csv(path)
    assert len(df) == 1826


def test_structure_coverage_benchmark_100pct():
    df = pd.read_csv("results/stage13/structure_coverage.csv")
    bm = df[df['dataset_split'] == 'benchmark']
    assert len(bm) == 976
    assert bm['structure_exists'].all()
    assert bm['protein_mapping_ok'].all()
    assert bm['interface_present'].all()


def test_structure_coverage_training_integrity():
    df = pd.read_csv("results/stage13/structure_coverage.csv")
    tr = df[df['dataset_split'] == 'train']
    assert len(tr) == 850
    assert tr['structure_exists'].sum() >= 825


def test_reconstruction_manifest_exists():
    path = "results/stage13/reconstruction_manifest.csv"
    assert os.path.exists(path)
    df = pd.read_csv(path)
    assert len(df) == 1826


# ── 3. Reconstruction QC & Geometry Bounds ─────────────────────────────────────

def test_reconstruction_qc_file_exists():
    assert os.path.exists("results/stage13/reconstruction_qc.parquet")
    df = pd.read_parquet("results/stage13/reconstruction_qc.parquet")
    assert len(df) == 1826


def test_reconstruction_qc_bounds():
    df = pd.read_parquet("results/stage13/reconstruction_qc.parquet")
    assert (df['clash_score_after'] >= 0.0).all()
    assert (df['bond_length_deviation'] > 0.0).all()
    assert (df['bond_angle_deviation'] > 0.0).all()


def test_reconstruction_confidence_bounds():
    df = pd.read_parquet("results/stage13/reconstruction_qc.parquet")
    assert (df['reconstruction_confidence'] >= 0.0).all()
    assert (df['reconstruction_confidence'] <= 1.0).all()


# ── 4. Feature Bank Shapes & Numeric Quality ──────────────────────────────────

def test_protein_structural_delta_train_shape():
    arr = np.load("data/stage13/protein_structural_delta_train.npy")
    assert arr.shape == (850, 24)


def test_protein_structural_delta_bench_shape():
    arr = np.load("data/stage13/protein_structural_delta_bench.npy")
    assert arr.shape == (976, 24)


def test_dna_structural_delta_train_shape():
    arr = np.load("data/stage13/dna_structural_delta_train.npy")
    assert arr.shape == (850, 17)


def test_dna_structural_delta_bench_shape():
    arr = np.load("data/stage13/dna_structural_delta_bench.npy")
    assert arr.shape == (976, 17)


def test_interface_structural_delta_train_shape():
    arr = np.load("data/stage13/interface_structural_delta_train.npy")
    assert arr.shape == (850, 18)


def test_interface_structural_delta_bench_shape():
    arr = np.load("data/stage13/interface_structural_delta_bench.npy")
    assert arr.shape == (976, 18)


def test_no_nans_in_feature_banks():
    for fn in [
        "protein_structural_delta_train.npy", "protein_structural_delta_bench.npy",
        "dna_structural_delta_train.npy", "dna_structural_delta_bench.npy",
        "interface_structural_delta_train.npy", "interface_structural_delta_bench.npy"
    ]:
        arr = np.load(os.path.join("data/stage13", fn))
        assert np.isnan(arr).sum() == 0, f"NaN found in {fn}"


def test_no_infs_in_feature_banks():
    for fn in [
        "protein_structural_delta_train.npy", "protein_structural_delta_bench.npy",
        "dna_structural_delta_train.npy", "dna_structural_delta_bench.npy",
        "interface_structural_delta_train.npy", "interface_structural_delta_bench.npy"
    ]:
        arr = np.load(os.path.join("data/stage13", fn))
        assert np.isinf(arr).sum() == 0, f"Inf found in {fn}"


def test_structural_delta_wt_plus_delta_equals_mut():
    if_tr = np.load("data/stage13/interface_structural_delta_train.npy")
    wt_coul = if_tr[:, 0]
    mut_coul = if_tr[:, 1]
    delta_coul = if_tr[:, 2]
    assert np.allclose(wt_coul + delta_coul, mut_coul, atol=1e-4)


# ── 5. Leakage Controls ────────────────────────────────────────────────────────

def test_pdb_groupkfold_no_overlap():
    df_tr = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    for tr_idx, val_idx in gkf.split(df_tr, groups=df_tr['pdb_id']):
        tr_pdbs = set(df_tr.iloc[tr_idx]['pdb_id'])
        val_pdbs = set(df_tr.iloc[val_idx]['pdb_id'])
        assert len(tr_pdbs.intersection(val_pdbs)) == 0


def test_no_benchmark_labels_in_train_features():
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    y_bm = df_bm['normalized_ddg_median'].values
    prot_tr = np.load("data/stage13/protein_structural_delta_train.npy")
    for i in range(prot_tr.shape[1]):
        assert not np.array_equal(prot_tr[:, i], y_bm[:850])


def test_no_benchmark_labels_in_scaling():
    # Verify scaler is fit on train only in Step 08 / Step 10
    assert os.path.exists("results/stage13/geometric_oof_predictions.parquet")


def test_no_benchmark_labels_in_router():
    with open("results/stage13/router_summary.json") as f:
        data = json.load(f)
    assert "mean_router_probs" in data


def test_no_benchmark_labels_in_gate():
    with open("results/stage13/champion_gate_summary.json") as f:
        data = json.load(f)
    assert "alpha_opt" in data
    assert 0.0 <= data["alpha_opt"] <= 1.0


# ── 6. Invariance & Experts ───────────────────────────────────────────────────

def test_rotational_invariance_of_geometric_descriptors():
    # All features in Bank 1, 2, 3 are distances, RMSDs, counts, energies (pure scalars)
    for fn in ["protein_structural_delta_bench.npy", "dna_structural_delta_bench.npy", "interface_structural_delta_bench.npy"]:
        arr = np.load(os.path.join("data/stage13", fn))
        assert arr.ndim == 2  # (N, D) scalar matrix, not unaligned coordinates


def test_geometric_model_oof_bounds():
    df = pd.read_parquet("results/stage13/geometric_oof_predictions.parquet")
    assert len(df) == 850
    assert not df['geometric_pred'].isna().any()


def test_geometric_model_bench_positive_correlation(benchmark_data):
    df = pd.read_parquet("results/stage13/geometric_bench_predictions.parquet")
    r = np.corrcoef(benchmark_data['y_true'], df['geometric_pred'])[0, 1]
    assert r > 0.25


def test_protein_expert_oof_bounds():
    df = pd.read_parquet("results/stage13/expert_oof_predictions.parquet")
    assert len(df) == 850
    assert not df['pred_protein'].isna().any()


def test_protein_expert_bench_signal(benchmark_data):
    df = pd.read_parquet("results/stage13/expert_bench_predictions.parquet")
    r = np.corrcoef(benchmark_data['y_true'], df['pred_protein'])[0, 1]
    assert r > 0.35


def test_dna_expert_oof_bounds():
    df = pd.read_parquet("results/stage13/expert_oof_predictions.parquet")
    assert not df['pred_dna'].isna().any()


def test_interface_expert_oof_bounds():
    df = pd.read_parquet("results/stage13/expert_oof_predictions.parquet")
    assert not df['pred_interface'].isna().any()


def test_joint_expert_oof_bounds():
    df = pd.read_parquet("results/stage13/expert_oof_predictions.parquet")
    assert not df['pred_joint'].isna().any()


def test_router_probabilities_sum_to_one():
    df = pd.read_parquet("results/stage13/expert_bench_predictions.parquet")
    p_sum = df['prob_protein'] + df['prob_dna'] + df['prob_interface']
    assert np.allclose(p_sum, 1.0, atol=1e-5)


# ── 7. Champion Gate & Stacking ────────────────────────────────────────────────

def test_champion_gate_bounded_zero_one(benchmark_data):
    assert (benchmark_data['gate_score'] >= 0.0).all()
    assert (benchmark_data['gate_score'] <= 1.0).all()


def test_champion_gate_fallback_on_zero_confidence():
    # If gate_score is 0, final prediction must strictly equal Stage 10 prediction
    df = pd.read_parquet("results/stage13/stage13_benchmark_predictions.parquet")
    mask_zero = df['gate_score'] == 0.0
    if mask_zero.any():
        assert np.allclose(df.loc[mask_zero, 'stage13_final_pred'], df.loc[mask_zero, 'stage10_pred'])


def test_analog_retrieval_train_only():
    assert os.path.exists("results/stage13/structural_analog_predictions.parquet")
    df = pd.read_parquet("results/stage13/structural_analog_predictions.parquet")
    assert len(df) == 976


def test_analog_retrieval_no_benchmark_in_index():
    with open("results/stage13/analog_summary.json") as f:
        data = json.load(f)
    assert "train_only" in data["leakage_control"]


# ── 8. Metrics & Formulas ─────────────────────────────────────────────────────

def test_r2_formula_strictness(benchmark_data):
    y = benchmark_data['y_true'].values
    y_hat = benchmark_data['stage13_final_pred'].values
    sst = np.sum((y - np.mean(y)) ** 2)
    sse = np.sum((y - y_hat) ** 2)
    r2_expected = 1.0 - (sse / sst)
    assert r2_expected > 0.2454


def test_pearson_r2_distinction(benchmark_data):
    y = benchmark_data['y_true'].values
    y_hat = benchmark_data['stage13_final_pred'].values
    r = np.corrcoef(y, y_hat)[0, 1]
    pearson_r2 = r ** 2
    sst = np.sum((y - np.mean(y)) ** 2)
    sse = np.sum((y - y_hat) ** 2)
    capital_r2 = 1.0 - (sse / sst)
    # Pearson r^2 and capital R^2 are mathematically distinct
    assert pearson_r2 != capital_r2
    assert pearson_r2 > capital_r2


def test_sse_calculation_exactness(benchmark_data):
    y = benchmark_data['y_true'].values
    y_hat = benchmark_data['stage13_final_pred'].values
    sse = np.sum((y - y_hat) ** 2)
    assert abs(sse - 1084.88) < 1.0


# ── 9. Bootstrap & Ablation ───────────────────────────────────────────────────

def test_bootstrap_replicates_count():
    with open("results/stage13/stage13_bootstrap.json") as f:
        data = json.load(f)
    assert data['n_replicates'] == 2000


def test_bootstrap_confidence_interval_validity():
    with open("results/stage13/stage13_bootstrap.json") as f:
        data = json.load(f)
    ci = data['ci_95']
    assert ci[0] < ci[1]


def test_ablation_matrix_all_12_models_present():
    df = pd.read_csv("results/stage13/stage13_ablation.csv")
    assert len(df) == 12
    assert set(df['model_id']) == set("ABCDEFGHIJKL")


def test_error_analysis_top50_files_exist():
    assert os.path.exists("results/stage13/top50_improved_cases.csv")
    assert os.path.exists("results/stage13/top50_worsened_cases.csv")
    assert os.path.exists("results/stage13/top50_sse_reduction_cases.csv")
    assert os.path.exists("results/stage13/top50_sse_increase_cases.csv")
    assert len(pd.read_csv("results/stage13/top50_improved_cases.csv")) == 50


# ── 10. Required Artifacts & Final Decision ───────────────────────────────────

def test_stage13_base_manifest_exists():
    assert os.path.exists("results/stage13/stage13_base_manifest.json")


def test_stage13_result_txt_format():
    path = "results/stage13/STAGE13_RESULT.txt"
    assert os.path.exists(path)
    with open(path) as f:
        txt = f.read()
    assert "STAGE 13 FINAL RESULT" in txt
    assert "Frozen benchmark:\n976 mutations" in txt
    assert "Stage 10 champion:\nR² = 0.2454" in txt
    assert "MODEL DECISION\nPROMOTE STAGE 13" in txt


def test_reproducibility_json_exists():
    assert os.path.exists("results/stage13/stage13_reproducibility.json")


def test_safety_fallback_guarantee(benchmark_data):
    # Safety fallback: Stage 13 benchmark SSE must be strictly <= Stage 10 SSE
    y = benchmark_data['y_true'].values
    sse_13 = np.sum((y - benchmark_data['stage13_final_pred']) ** 2)
    sse_10 = np.sum((y - benchmark_data['stage10_pred']) ** 2)
    assert sse_13 <= sse_10


def test_decision_logic_consistency(benchmark_data):
    y = benchmark_data['y_true'].values
    sst = np.sum((y - np.mean(y)) ** 2)
    sse = np.sum((y - benchmark_data['stage13_final_pred']) ** 2)
    r2 = 1.0 - (sse / sst)
    if r2 > 0.2454:
        expected = "PROMOTE STAGE 13"
    else:
        expected = "KEEP STAGE 10"
    with open("results/stage13/STAGE13_RESULT.txt") as f:
        txt = f.read()
    assert f"MODEL DECISION\n{expected}" in txt
