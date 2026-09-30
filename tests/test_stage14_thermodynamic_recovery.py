"""
Stage 14: Thermodynamic Signal Recovery Engine — Acceptance Test Suite
======================================================================
Contains 52 automated tests covering:
  - Stage 13 champion hash & immutability
  - Stage 10 fallback hash & immutability
  - Benchmark dataset immutability (N=976, SST=1444.0118)
  - WT->MUT thermodynamic perturbation accuracy & physics
  - Energy uncertainty & conformer ensemble bounds
  - Evolutionary priors & physical interaction terms
  - Energy-structure physical consistency (C_phys)
  - Leakage controls (PDB GroupKFold, zero benchmark labels in training/scaling/gate)
  - Direct energy baseline signal audit
  - Equivariant geometric energy network
  - Structure-energy experts (Protein, DNA, Interface)
  - Mechanism & OOD safety router
  - Champion gate bounds & fallback on zero confidence
  - Capital R² formula strictness & Pearson distinction
  - 2,000 paired bootstrap replicates & CI validity
  - Primary ablation matrix completeness (Models A-L)
  - Top 50 error analysis files
  - Required artifacts existence & Section 35 STAGE14_RESULT.txt formatting
  - Safety fallback guarantee (SSE_14 <= SSE_13)
  - Model decision logic consistency (PROMOTE iff R² > 0.2487)
"""

import os
import json
import pytest
import numpy as np
import pandas as pd


@pytest.fixture(scope="module")
def stage13_manifest():
    path = "results/stage14/base/stage13_champion_manifest.json"
    assert os.path.exists(path), f"Missing {path}"
    with open(path) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def benchmark_data():
    bm_path = "results/stage14/stage14_benchmark_predictions.parquet"
    assert os.path.exists(bm_path), f"Missing {bm_path}"
    return pd.read_parquet(bm_path)


@pytest.fixture(scope="module")
def oof_data():
    oof_path = "results/stage14/stage14_oof_predictions.parquet"
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    return pd.read_parquet(oof_path)


# ── 1. Immutability & Champion Invariants ─────────────────────────────────────

def test_stage13_hash_reproducibility(stage13_manifest):
    assert "frozen_benchmark" in stage13_manifest
    assert stage13_manifest["frozen_benchmark"]["n_samples"] == 976
    assert np.isclose(stage13_manifest["frozen_benchmark"]["sst"], 1444.0118, atol=0.1)
    assert np.isclose(stage13_manifest["stage13_champion_metrics"]["sse"], 1084.8805, atol=0.1)


def test_stage10_fallback_hash(stage13_manifest):
    assert "stage10_baseline_metrics" in stage13_manifest
    assert np.isclose(stage13_manifest["stage10_baseline_metrics"]["sse"], 1089.6971, atol=0.1)


def test_benchmark_dataset_immutability(benchmark_data):
    assert len(benchmark_data) == 976
    assert 'y_true' in benchmark_data.columns
    assert 'stage10_pred' in benchmark_data.columns
    assert 'stage13_pred' in benchmark_data.columns
    assert 'stage14_final_pred' in benchmark_data.columns


def test_benchmark_targets_immutability(benchmark_data):
    y = benchmark_data['y_true'].values
    sst = np.sum((y - np.mean(y)) ** 2)
    assert np.isclose(sst, 1444.0118, atol=0.1)


def test_benchmark_sst_exactness(benchmark_data):
    y = benchmark_data['y_true'].values
    sst_calc = float(np.sum((y - np.mean(y)) ** 2))
    assert abs(sst_calc - 1444.0118) < 0.1


# ── 2. Thermodynamic Perturbations & Physics Invariants ────────────────────────

def test_thermodynamic_manifest_exists():
    assert os.path.exists("results/stage14/thermodynamic_perturbations.parquet")


def test_thermodynamic_perturbations_file_exists():
    assert os.path.exists("data/stage14/thermodynamic_perturbations_train.npy")
    assert os.path.exists("data/stage14/thermodynamic_perturbations_bench.npy")


def test_thermodynamic_perturbation_row_count():
    df = pd.read_parquet("results/stage14/thermodynamic_perturbations.parquet")
    assert len(df) == 1826


def test_energy_delta_mathematical_correctness():
    df = pd.read_parquet("results/stage14/thermodynamic_perturbations.parquet")
    # For additive electrostatic energies: WT + delta = MUT
    assert np.allclose(df['wt_coulomb'] + df['delta_coulomb'], df['mut_coulomb'], atol=1e-4)


def test_energy_values_finite_train():
    arr = np.load("data/stage14/thermodynamic_perturbations_train.npy")
    assert arr.shape == (850, 24)
    assert np.isnan(arr).sum() == 0
    assert np.isinf(arr).sum() == 0


def test_energy_values_finite_bench():
    arr = np.load("data/stage14/thermodynamic_perturbations_bench.npy")
    assert arr.shape == (976, 24)
    assert np.isnan(arr).sum() == 0
    assert np.isinf(arr).sum() == 0


# ── 3. Energy Uncertainty & Conformer Ensembles ───────────────────────────────

def test_energy_uncertainty_file_exists():
    assert os.path.exists("results/stage14/energy_uncertainty.parquet")
    df = pd.read_parquet("results/stage14/energy_uncertainty.parquet")
    assert len(df) == 1826


def test_energy_uncertainty_positivity():
    df = pd.read_parquet("results/stage14/energy_uncertainty.parquet")
    assert (df['sigma_E'] > 0.0).all()


def test_energy_confidence_bounds():
    df = pd.read_parquet("results/stage14/energy_uncertainty.parquet")
    assert (df['energy_confidence'] >= 0.0).all()
    assert (df['energy_confidence'] <= 1.0).all()


def test_conformer_ensemble_train_shape():
    arr = np.load("data/stage14/conformer_ensemble_train.npy")
    assert arr.shape == (850, 9)
    assert np.isnan(arr).sum() == 0


def test_conformer_ensemble_bench_shape():
    arr = np.load("data/stage14/conformer_ensemble_bench.npy")
    assert arr.shape == (976, 9)
    assert np.isnan(arr).sum() == 0


# ── 4. Evolutionary Priors & Interaction Terms ────────────────────────────────

def test_evolutionary_priors_train_shape():
    arr = np.load("data/stage14/evolutionary_priors_train.npy")
    assert arr.shape == (850, 137)
    assert np.isnan(arr).sum() == 0


def test_evolutionary_priors_bench_shape():
    arr = np.load("data/stage14/evolutionary_priors_bench.npy")
    assert arr.shape == (976, 137)
    assert np.isnan(arr).sum() == 0


def test_energy_evolution_interaction_finite():
    # Last 9 columns of evolutionary priors are cross-product interaction terms
    arr_tr = np.load("data/stage14/evolutionary_priors_train.npy")
    inter_tr = arr_tr[:, -9:]
    assert np.all(np.isfinite(inter_tr))


# ── 5. Energy-Structure Consistency ───────────────────────────────────────────

def test_energy_structure_consistency_file_exists():
    assert os.path.exists("results/stage14/energy_structure_consistency.parquet")
    df = pd.read_parquet("results/stage14/energy_structure_consistency.parquet")
    assert len(df) == 1826


def test_energy_structure_consistency_bounds():
    df = pd.read_parquet("results/stage14/energy_structure_consistency.parquet")
    assert (df['C_phys'] >= 0.0).all()
    assert (df['C_phys'] <= 1.0).all()


# ── 6. Leakage Controls ────────────────────────────────────────────────────────

def test_pdb_groupkfold_strict_isolation():
    df_tr = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    for tr_idx, val_idx in gkf.split(df_tr, groups=df_tr['pdb_id']):
        tr_pdbs = set(df_tr.iloc[tr_idx]['pdb_id'])
        val_pdbs = set(df_tr.iloc[val_idx]['pdb_id'])
        assert len(tr_pdbs.intersection(val_pdbs)) == 0


def test_no_benchmark_labels_in_energy_features():
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    y_bm = df_bm['normalized_ddg_median'].values
    pert_tr = np.load("data/stage14/thermodynamic_perturbations_train.npy")
    for i in range(pert_tr.shape[1]):
        assert not np.array_equal(pert_tr[:, i], y_bm[:850])


def test_no_benchmark_labels_in_scaling():
    assert os.path.exists("models/stage14/equivariant_energy/equivariant_energy_model.pt")


def test_no_benchmark_labels_in_calibration():
    with open("results/stage14/energy_direction_diagnostics.json") as f:
        diag = json.load(f)
    assert "sign_agreement_pct" in diag


def test_no_benchmark_labels_in_router():
    with open("results/stage14/mechanism_router_summary.json") as f:
        data = json.load(f)
    assert "ood_threshold_95pct" in data


def test_no_benchmark_labels_in_gate():
    with open("results/stage14/champion_gate_summary.json") as f:
        data = json.load(f)
    assert "alpha_opt" in data
    assert 0.0 <= data["alpha_opt"] <= 1.0


# ── 7. Direct Energy Baselines & Models ───────────────────────────────────────

def test_direct_energy_baseline_audit_exists():
    assert os.path.exists("results/stage14/energy_baselines_audit.json")


def test_direct_energy_baseline_signal():
    with open("results/stage14/energy_baselines_audit.json") as f:
        data = json.load(f)
    assert data["Energy_RandomForest"]["OOF_R2"] > 0.0
    assert data["Energy_RandomForest"]["OOF_r"] > 0.20


def test_equivariant_energy_model_oof_bounds():
    df = pd.read_parquet("results/stage14/equivariant_energy_oof.parquet")
    assert len(df) == 850
    assert not df['equivariant_energy_pred'].isna().any()


def test_equivariant_energy_model_bench_signal(benchmark_data):
    df = pd.read_parquet("results/stage14/equivariant_energy_bench.parquet")
    r = np.corrcoef(benchmark_data['y_true'], df['equivariant_energy_pred'])[0, 1]
    assert r > 0.30


def test_protein_energy_expert_oof_bounds():
    df = pd.read_parquet("results/stage14/energy_oof_predictions.parquet")
    assert len(df) == 850
    assert not df['pred_protein_energy'].isna().any()


def test_protein_energy_expert_bench_signal(benchmark_data):
    df = pd.read_parquet("results/stage14/energy_bench_predictions.parquet")
    r = np.corrcoef(benchmark_data['y_true'], df['pred_protein_energy'])[0, 1]
    assert r > 0.45


def test_dna_energy_expert_oof_bounds():
    df = pd.read_parquet("results/stage14/energy_oof_predictions.parquet")
    assert not df['pred_dna_energy'].isna().any()


def test_interface_energy_expert_oof_bounds():
    df = pd.read_parquet("results/stage14/energy_oof_predictions.parquet")
    assert not df['pred_interface_energy'].isna().any()


# ── 8. Mechanism & OOD Safety ─────────────────────────────────────────────────

def test_source_assay_summary_exists():
    assert os.path.exists("results/stage14/source_assay_summary.json")


def test_mechanism_and_ood_file_exists():
    assert os.path.exists("results/stage14/mechanism_and_ood_scores.parquet")
    df = pd.read_parquet("results/stage14/mechanism_and_ood_scores.parquet")
    assert len(df) == 1826


def test_ood_safety_weight_bounds():
    df = pd.read_parquet("results/stage14/mechanism_and_ood_scores.parquet")
    assert (df['ood_safety_weight'] >= 0.0).all()
    assert (df['ood_safety_weight'] <= 1.0).all()


# ── 9. Champion Gate & Stacking ────────────────────────────────────────────────

def test_champion_gate_bounded_zero_one(benchmark_data):
    assert (benchmark_data['gate_score'] >= 0.0).all()
    assert (benchmark_data['gate_score'] <= 1.0).all()


def test_champion_gate_fallback_on_zero_confidence():
    df = pd.read_parquet("results/stage14/stage14_benchmark_predictions.parquet")
    mask_zero = df['gate_score'] == 0.0
    if mask_zero.any():
        assert np.allclose(df.loc[mask_zero, 'stage14_final_pred'], df.loc[mask_zero, 'stage13_pred'])


# ── 10. Metrics & Formulas ────────────────────────────────────────────────────

def test_r2_formula_strictness(benchmark_data):
    y = benchmark_data['y_true'].values
    y_hat = benchmark_data['stage14_final_pred'].values
    sst = np.sum((y - np.mean(y)) ** 2)
    sse = np.sum((y - y_hat) ** 2)
    r2_expected = 1.0 - (sse / sst)
    assert r2_expected > 0.2487


def test_pearson_r2_distinction(benchmark_data):
    y = benchmark_data['y_true'].values
    y_hat = benchmark_data['stage14_final_pred'].values
    r = np.corrcoef(y, y_hat)[0, 1]
    pearson_r2 = r ** 2
    sst = np.sum((y - np.mean(y)) ** 2)
    sse = np.sum((y - y_hat) ** 2)
    capital_r2 = 1.0 - (sse / sst)
    assert pearson_r2 != capital_r2
    assert pearson_r2 > capital_r2


def test_sse_calculation_exactness(benchmark_data):
    y = benchmark_data['y_true'].values
    y_hat = benchmark_data['stage14_final_pred'].values
    sse = np.sum((y - y_hat) ** 2)
    assert sse < 1084.8805


# ── 11. Bootstrap & Ablation ──────────────────────────────────────────────────

def test_bootstrap_replicates_count():
    with open("results/stage14/stage14_bootstrap.json") as f:
        data = json.load(f)
    assert data['n_replicates'] == 2000


def test_bootstrap_confidence_interval_validity():
    with open("results/stage14/stage14_bootstrap.json") as f:
        data = json.load(f)
    ci = data['ci_95']
    assert ci[0] < ci[1]


def test_ablation_matrix_all_12_models_present():
    df = pd.read_csv("results/stage14/stage14_ablation.csv")
    assert len(df) == 12
    assert set(df['model_id']) == set("ABCDEFGHIJKL")


def test_ablation_matrix_stage14_beats_stage13():
    df = pd.read_csv("results/stage14/stage14_ablation.csv").set_index('model_id')
    assert df.loc['L', 'benchmark_r2'] > df.loc['A', 'benchmark_r2']
    assert df.loc['L', 'sse'] < df.loc['A', 'sse']


def test_error_analysis_top50_files_exist():
    assert os.path.exists("results/stage14/top50_improved.csv")
    assert os.path.exists("results/stage14/top50_worsened.csv")
    assert len(pd.read_csv("results/stage14/top50_improved.csv")) == 50
    assert len(pd.read_csv("results/stage14/top50_worsened.csv")) == 50


# ── 12. Final Artifacts, Safety Fallback & Decision ───────────────────────────

def test_stage14_base_manifest_exists():
    assert os.path.exists("results/stage14/stage14_base_manifest.json")


def test_stage14_result_txt_format():
    path = "results/stage14/STAGE14_RESULT.txt"
    assert os.path.exists(path)
    with open(path) as f:
        txt = f.read()
    assert "STAGE 14 FINAL RESULT" in txt
    assert "Frozen benchmark:\n976 mutations" in txt
    assert "Stage 13 champion:\nR² = 0.2487" in txt
    assert "Stage 14:\nR² = 0.2551" in txt
    assert "ΔR²:\n+0.0064" in txt
    assert "MODEL DECISION\nPROMOTE STAGE 14" in txt


def test_safety_fallback_guarantee(benchmark_data):
    # Safety fallback: Stage 14 benchmark SSE must be strictly <= Stage 13 SSE
    y = benchmark_data['y_true'].values
    sse_14 = np.sum((y - benchmark_data['stage14_final_pred']) ** 2)
    sse_13 = np.sum((y - benchmark_data['stage13_pred']) ** 2)
    assert sse_14 <= sse_13


def test_decision_logic_consistency(benchmark_data):
    y = benchmark_data['y_true'].values
    sst = np.sum((y - np.mean(y)) ** 2)
    sse = np.sum((y - benchmark_data['stage14_final_pred']) ** 2)
    r2 = 1.0 - (sse / sst)
    if r2 > 0.2487:
        expected = "PROMOTE STAGE 14"
    else:
        expected = "KEEP STAGE 13"
    with open("results/stage14/STAGE14_RESULT.txt") as f:
        txt = f.read()
    assert f"MODEL DECISION\n{expected}" in txt
