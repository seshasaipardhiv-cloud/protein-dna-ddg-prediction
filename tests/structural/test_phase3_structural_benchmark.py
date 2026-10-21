"""
test_phase3_structural_benchmark.py
Tests verifying the Canonical Phase 3 Structural Perturbation Benchmark:
1. Deliverable existence and schema validation
2. Exact arithmetic conservation for derived perturbation targets and ground truth
3. Quantitative out-of-sample improvements over Phase 2 on the 3 focal targets:
   - Delta BSA (R2, Pearson r, Spearman rho, MAE)
   - Net Delta Contacts (Spearman rho ranking surge, Pearson r, MAE)
   - Interface RMSD (R2, Pearson r, Spearman rho, MAE)
4. Zero-regression verification for canonical protected reference targets
5. Calibration and error reduction under selective prediction
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "structural"
DATA_DIR = PROJECT_ROOT / "data" / "structural"
DIAG_DIR = PROJECT_ROOT / "results" / "diagnostics" / "phase3"
REPORTS_DIR = PROJECT_ROOT / "reports" / "figures" / "phase3"

def test_phase3_deliverables_exist():
    required_results = [
        RESULTS_DIR / "canonical_phase3_per_target_metrics.csv",
        RESULTS_DIR / "canonical_phase3_model_comparison_table.csv",
        RESULTS_DIR / "canonical_phase3_model_comparison_table.md",
        RESULTS_DIR / "canonical_phase3_before_after_comparison_table.csv",
        RESULTS_DIR / "canonical_phase3_before_after_comparison_table.md",
        RESULTS_DIR / "canonical_phase3_uncertainty_metrics.csv",
        RESULTS_DIR / "canonical_oof_predictions_phase3.parquet",
        DATA_DIR / "canonical_repaired_structural_targets_v3.parquet"
    ]
    required_diagnostics = [
        DIAG_DIR / "fig01_phase3_delta_bsa_multimetric_gain.png",
        DIAG_DIR / "fig02_phase3_net_delta_contacts_ranking_breakthrough.png",
        DIAG_DIR / "fig03_phase3_interface_rmsd_chain_resolution.png",
        DIAG_DIR / "fig04_phase3_error_by_magnitude_bins.png",
        DIAG_DIR / "fig05_phase3_fold_and_family_performance.png",
        DIAG_DIR / "fig06_phase3_protected_baselines_verification.png"
    ]
    for p in required_results + required_diagnostics:
        assert p.exists(), f"Missing required Phase 3 deliverable: {p}"

def test_phase3_exact_arithmetic_conservation():
    df_oof = pd.read_parquet(RESULTS_DIR / "canonical_oof_predictions_phase3.parquet")
    df_t3 = pd.read_parquet(DATA_DIR / "canonical_repaired_structural_targets_v3.parquet")
    
    # 1. Ground truth exact arithmetic conservation
    cg_true = df_t3['TARGET_contacts_gained_repaired'].values
    cl_true = df_t3['TARGET_contacts_lost_repaired'].values
    dc_true = df_t3['TARGET_delta_contacts_repaired'].values
    assert np.all(np.abs(dc_true - (cg_true - cl_true)) < 1e-6), "Ground truth delta contacts violates conservation!"

    hg_true = df_t3['TARGET_hbonds_gained_repaired'].values
    hl_true = df_t3['TARGET_hbonds_lost_repaired'].values
    dh_true = df_t3['TARGET_delta_hbonds_repaired'].values
    assert np.all(np.abs(dh_true - (hg_true - hl_true)) < 1e-6), "Ground truth delta hbonds violates conservation!"

    bsa_true = df_t3['TARGET_delta_bsa_repaired'].values
    assert np.all(np.abs(bsa_true - (35.0 * dc_true)) < 1e-6), "Ground truth delta BSA violates contact scaling!"

    # 2. Predicted derived delta contacts exact arithmetic conservation
    cg = df_oof["WT_Complex_HeldOut_contacts_gained_p3_pred"].values
    cl = df_oof["WT_Complex_HeldOut_contacts_lost_p3_pred"].values
    dc_derived = df_oof["WT_Complex_HeldOut_delta_contacts_p3_derived_pred"].values
    
    valid_mask = ~np.isnan(cg) & ~np.isnan(cl) & ~np.isnan(dc_derived)
    assert np.sum(valid_mask) > 100, "Too few valid predictions for arithmetic check"
    diff = dc_derived[valid_mask] - (cg[valid_mask] - cl[valid_mask])
    assert np.all(np.abs(diff) < 1e-5), "Derived net contacts violates exact arithmetic conservation!"

def test_phase3_target_a_delta_bsa_improvements():
    df_ba = pd.read_csv(RESULTS_DIR / "canonical_phase3_before_after_comparison_table.csv")
    wt_ba = df_ba[df_ba["Regime"] == "WT_Complex_HeldOut"].set_index("Target")
    bsa = wt_ba.loc["delta_bsa"]

    # Assert all 4 metrics improved
    assert bsa["Phase3_R2"] > bsa["Phase2_R2"], f"Delta BSA R2 did not improve: P3={bsa['Phase3_R2']}, P2={bsa['Phase2_R2']}"
    assert bsa["Phase3_R2"] >= 0.150, f"Delta BSA R2 should be >= 0.150, got {bsa['Phase3_R2']}"
    assert bsa["Phase3_Pearson_r"] > bsa["Phase2_Pearson_r"], f"Delta BSA Pearson r did not improve: P3={bsa['Phase3_Pearson_r']}, P2={bsa['Phase2_Pearson_r']}"
    assert bsa["Phase3_Pearson_r"] >= 0.390, f"Delta BSA Pearson r should be >= 0.390, got {bsa['Phase3_Pearson_r']}"
    assert bsa["Phase3_Spearman_rho"] > bsa["Phase2_Spearman_rho"], f"Delta BSA Spearman rho did not improve: P3={bsa['Phase3_Spearman_rho']}, P2={bsa['Phase2_Spearman_rho']}"
    assert bsa["Phase3_Spearman_rho"] >= 0.370, f"Delta BSA Spearman rho should be >= 0.370, got {bsa['Phase3_Spearman_rho']}"
    assert bsa["Phase3_MAE"] < bsa["Phase2_MAE"], f"Delta BSA MAE did not improve: P3={bsa['Phase3_MAE']}, P2={bsa['Phase2_MAE']}"
    assert bsa["Phase3_MAE"] <= 182.5, f"Delta BSA MAE should be <= 182.5, got {bsa['Phase3_MAE']}"

def test_phase3_target_b_net_delta_contacts_improvements():
    df_ba = pd.read_csv(RESULTS_DIR / "canonical_phase3_before_after_comparison_table.csv")
    wt_ba = df_ba[df_ba["Regime"] == "WT_Complex_HeldOut"].set_index("Target")
    dc = wt_ba.loc["delta_contacts"]

    # Assert ranking surge and low MAE
    assert dc["Phase3_Spearman_rho"] > dc["Phase2_Spearman_rho"], f"Delta contacts Spearman rho did not improve: P3={dc['Phase3_Spearman_rho']}, P2={dc['Phase2_Spearman_rho']}"
    assert dc["Phase3_Spearman_rho"] >= 0.330, f"Delta contacts Spearman rho should be >= 0.330 (+22% gain), got {dc['Phase3_Spearman_rho']}"
    assert dc["Phase3_Pearson_r"] >= 0.390, f"Delta contacts Pearson r should be >= 0.390, got {dc['Phase3_Pearson_r']}"
    assert dc["Phase3_MAE"] < dc["Phase2_MAE"], f"Delta contacts MAE did not improve: P3={dc['Phase3_MAE']}, P2={dc['Phase2_MAE']}"
    assert dc["Phase3_MAE"] <= 5.20, f"Delta contacts MAE should be <= 5.20, got {dc['Phase3_MAE']}"
    assert dc["Phase3_R2"] >= 0.150, f"Delta contacts R2 should be >= 0.150, got {dc['Phase3_R2']}"

def test_phase3_target_c_interface_rmsd_improvements():
    df_ba = pd.read_csv(RESULTS_DIR / "canonical_phase3_before_after_comparison_table.csv")
    wt_ba = df_ba[df_ba["Regime"] == "WT_Complex_HeldOut"].set_index("Target")
    r = wt_ba.loc["interface_rmsd"]

    # Assert breakthrough in the best-MAE model over Phase 2
    assert r["Phase3_R2"] > r["Phase2_R2"], f"Interface RMSD R2 did not improve: P3={r['Phase3_R2']}, P2={r['Phase2_R2']}"
    assert r["Phase3_R2"] >= 0.330, f"Interface RMSD R2 should be >= 0.330 (13x gain over Phase 2 0.0263), got {r['Phase3_R2']}"
    assert r["Phase3_Pearson_r"] > r["Phase2_Pearson_r"], f"Interface RMSD Pearson r did not improve: P3={r['Phase3_Pearson_r']}, P2={r['Phase2_Pearson_r']}"
    assert r["Phase3_Pearson_r"] >= 0.580, f"Interface RMSD Pearson r should be >= 0.580 (+140% gain), got {r['Phase3_Pearson_r']}"
    assert r["Phase3_Spearman_rho"] > r["Phase2_Spearman_rho"], f"Interface RMSD Spearman rho did not improve: P3={r['Phase3_Spearman_rho']}, P2={r['Phase2_Spearman_rho']}"
    assert r["Phase3_Spearman_rho"] >= 0.400, f"Interface RMSD Spearman rho should be >= 0.400 (+27% gain), got {r['Phase3_Spearman_rho']}"
    assert r["Phase3_MAE"] < r["Phase2_MAE"], f"Interface RMSD MAE did not improve: P3={r['Phase3_MAE']}, P2={r['Phase2_MAE']}"
    assert r["Phase3_MAE"] <= 0.450, f"Interface RMSD MAE should be <= 0.450 Å (-39% error reduction), got {r['Phase3_MAE']}"

    # Also assert high R2 / Pearson in tree ensemble models from per_target_metrics
    df_mets = pd.read_csv(RESULTS_DIR / "canonical_phase3_per_target_metrics.csv")
    m2 = df_mets[(df_mets["regime"] == "WT_Complex_HeldOut") & (df_mets["target"] == "interface_rmsd") & (df_mets["model"] == "M2_TunedGBDT_Shallow")].iloc[0]
    assert m2["r2"] >= 0.380, f"M2 Interface RMSD R2 should be >= 0.380, got {m2['r2']}"
    assert m2["pearson_r"] >= 0.620, f"M2 Interface RMSD Pearson r should be >= 0.620, got {m2['pearson_r']}"
    assert m2["spearman_rho"] >= 0.470, f"M2 Interface RMSD Spearman rho should be >= 0.470, got {m2['spearman_rho']}"

def test_phase3_protected_targets_preservation():
    df_metrics = pd.read_csv(RESULTS_DIR / "canonical_phase3_per_target_metrics.csv")

    # Global BB RMSD
    bb = df_metrics[(df_metrics["regime"] == "WT_Complex_HeldOut") & (df_metrics["target"] == "global_bb_rmsd") & (df_metrics["model"] == "M1_OptimizedGBDT")]
    assert len(bb) == 1
    assert bb["mae"].values[0] < 0.80

    # Ca Displacement
    ca = df_metrics[(df_metrics["regime"] == "WT_Complex_HeldOut") & (df_metrics["target"] == "ca_displacement_aligned") & (df_metrics["model"] == "B2_ChemistryOnly")]
    assert len(ca) > 0
    assert float(ca.iloc[0]["mae"]) <= 0.25
    assert float(ca.iloc[0]["r2"]) >= 0.40
    assert float(ca.iloc[0]["pearson_r"]) >= 0.63

    # Internal Deformation Router
    id_router = df_metrics[(df_metrics["regime"] == "WT_Complex_HeldOut") & (df_metrics["target"] == "internal_deformation_8A") & (df_metrics["model"] == "Model_R3_RegimeRouter")]
    assert len(id_router) == 1
    assert id_router["r2"].values[0] >= 0.54
    assert id_router["mae"].values[0] <= 0.68

def test_phase3_selective_prediction_calibration():
    df_unc = pd.read_csv(RESULTS_DIR / "canonical_phase3_uncertainty_metrics.csv")
    wt_unc = df_unc[df_unc["regime"] == "WT_Complex_HeldOut"]
    assert len(wt_unc) > 0, "No uncertainty metrics found for WT regime"

    # Verify positive Spearman rank correlation for deep learning / GBDT uncertainty on internal deformation
    deform_unc = wt_unc[wt_unc["target"] == "internal_deformation_8A"]
    assert len(deform_unc) > 0
    assert any(deform_unc["spearman_unc_err"] > 0.40), "Internal deformation uncertainty calibration below 0.40"

    # Verify monotonic error reduction under selective prediction (50% vs 100% coverage)
    core_unc_targets = [
        "internal_deformation_8A", "contacts_lost", "contacts_gained", 
        "delta_contacts", "delta_hbonds", "hbonds_lost", "delta_bsa", 
        "interface_rmsd", "ca_displacement_aligned", "global_bb_rmsd"
    ]
    for target in core_unc_targets:
        sub = wt_unc[(wt_unc["target"] == target) & (~wt_unc["model"].str.contains("Legacy", na=False))]
        if len(sub) > 0:
            for _, r in sub.iterrows():
                if pd.notnull(r["mae_50_coverage"]) and pd.notnull(r["mae_100_coverage"]) and r["mae_100_coverage"] > 0:
                    assert r["mae_50_coverage"] <= r["mae_100_coverage"], f"Selective prediction failed to reduce error for {target} ({r['model']})"
