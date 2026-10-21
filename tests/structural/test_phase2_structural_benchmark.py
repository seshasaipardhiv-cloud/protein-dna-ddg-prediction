"""
test_phase2_structural_benchmark.py
Tests verifying the Canonical Phase 2 Structural Perturbation Benchmark:
1. Deliverable existence and schema validation
2. Exact arithmetic conservation for derived perturbation targets
3. Quantitative out-of-sample improvements over V2 baseline on weak targets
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
DIAG_DIR = PROJECT_ROOT / "results" / "diagnostics" / "phase2"
REPORTS_DIR = PROJECT_ROOT / "reports" / "figures" / "phase2"

def test_phase2_deliverables_exist():
    required_results = [
        RESULTS_DIR / "canonical_phase2_per_target_metrics.csv",
        RESULTS_DIR / "canonical_phase2_model_comparison_table.csv",
        RESULTS_DIR / "canonical_phase2_model_comparison_table.md",
        RESULTS_DIR / "canonical_phase2_before_after_comparison_table.csv",
        RESULTS_DIR / "canonical_phase2_before_after_comparison_table.md",
        RESULTS_DIR / "canonical_phase2_uncertainty_metrics.csv",
        RESULTS_DIR / "canonical_oof_predictions_phase2.parquet"
    ]
    required_diagnostics = [
        DIAG_DIR / "fig01_phase2_net_delta_contacts_improvement.png",
        DIAG_DIR / "fig02_phase2_hbonds_gained_r2_improvement.png",
        DIAG_DIR / "fig03_phase2_delta_bsa_divergence_resolution.png",
        DIAG_DIR / "fig04_phase2_contacts_lost_improvement.png",
        DIAG_DIR / "fig05_phase2_error_by_magnitude_bins.png",
        DIAG_DIR / "fig06_phase2_protected_models_stability.png"
    ]
    for p in required_results + required_diagnostics:
        assert p.exists(), f"Missing required Phase 2 deliverable: {p}"

def test_phase2_arithmetic_conservation():
    df_oof = pd.read_parquet(RESULTS_DIR / "canonical_oof_predictions_phase2.parquet")
    
    # Check WT regime derived delta contacts = contacts_gained_p2 - contacts_lost_p2
    cg = df_oof["WT_Complex_HeldOut_contacts_gained_p2_pred"].values
    cl = df_oof["WT_Complex_HeldOut_contacts_lost_p2_pred"].values
    dc_derived = df_oof["WT_Complex_HeldOut_delta_contacts_p2_derived_pred"].values
    
    valid_mask = ~np.isnan(cg) & ~np.isnan(cl) & ~np.isnan(dc_derived)
    assert np.sum(valid_mask) > 100, "Too few valid predictions for arithmetic check"
    diff = dc_derived[valid_mask] - (cg[valid_mask] - cl[valid_mask])
    assert np.all(np.abs(diff) < 1e-5), "Derived net contacts violates exact arithmetic conservation!"

def test_phase2_improvements_over_v2():
    df_ba = pd.read_csv(RESULTS_DIR / "canonical_phase2_before_after_comparison_table.csv")
    wt_ba = df_ba[df_ba["Regime"] == "WT_Complex_HeldOut"].set_index("Target")

    # 1. Net Delta Contacts
    dc = wt_ba.loc["delta_contacts"]
    assert dc["Phase2_R2"] > dc["V2_R2"], f"Delta contacts R2 did not improve: P2={dc['Phase2_R2']}, V2={dc['V2_R2']}"
    assert dc["Phase2_R2"] >= 0.14, f"Delta contacts R2 should be >= 0.14, got {dc['Phase2_R2']}"
    assert dc["Phase2_Pearson_r"] > dc["V2_Pearson_r"], f"Delta contacts Pearson r did not improve: P2={dc['Phase2_Pearson_r']}, V2={dc['V2_Pearson_r']}"
    assert dc["Phase2_Pearson_r"] >= 0.38, f"Delta contacts Pearson r should be >= 0.38, got {dc['Phase2_Pearson_r']}"
    assert dc["Phase2_MAE"] <= dc["V2_MAE"], f"Delta contacts MAE regressed: P2={dc['Phase2_MAE']}, V2={dc['V2_MAE']}"

    # 2. HBonds Gained
    hg = wt_ba.loc["hbonds_gained"]
    assert hg["Phase2_R2"] > hg["V2_R2"], f"HBonds gained R2 did not improve: P2={hg['Phase2_R2']}, V2={hg['V2_R2']}"
    assert hg["Phase2_R2"] >= 0.20, f"HBonds gained R2 should be >= 0.20, got {hg['Phase2_R2']}"
    assert hg["Phase2_Pearson_r"] > hg["V2_Pearson_r"]
    assert hg["Phase2_MAE"] < hg["V2_MAE"], f"HBonds gained MAE did not improve: P2={hg['Phase2_MAE']}, V2={hg['V2_MAE']}"

    # 3. Delta BSA
    bsa = wt_ba.loc["delta_bsa"]
    assert bsa["Phase2_R2"] > bsa["V2_R2"], f"Delta BSA R2 did not improve: P2={bsa['Phase2_R2']}, V2={bsa['V2_R2']}"
    assert bsa["Phase2_R2"] >= 0.12, f"Delta BSA R2 should be >= 0.12, got {bsa['Phase2_R2']}"
    assert bsa["Phase2_Pearson_r"] > bsa["V2_Pearson_r"]
    assert bsa["Phase2_MAE"] < bsa["V2_MAE"]

    # 4. Contacts Lost
    cl = wt_ba.loc["contacts_lost"]
    assert cl["Phase2_R2"] > cl["V2_R2"]
    assert cl["Phase2_R2"] >= 0.22, f"Contacts lost R2 should be >= 0.22, got {cl['Phase2_R2']}"
    assert cl["Phase2_Pearson_r"] > cl["V2_Pearson_r"]
    assert cl["Phase2_MAE"] < cl["V2_MAE"]

    # 5. Delta HBonds
    dh = wt_ba.loc["delta_hbonds"]
    assert dh["Phase2_R2"] > dh["V2_R2"]
    assert dh["Phase2_R2"] >= 0.20, f"Delta HBonds R2 should be >= 0.20, got {dh['Phase2_R2']}"
    assert dh["Phase2_Pearson_r"] > dh["V2_Pearson_r"]
    assert dh["Phase2_MAE"] < dh["V2_MAE"]

def test_protected_targets_preservation():
    df_metrics = pd.read_csv(RESULTS_DIR / "canonical_phase2_per_target_metrics.csv")

    # Global BB RMSD
    bb = df_metrics[(df_metrics["regime"] == "WT_Complex_HeldOut") & (df_metrics["target"] == "global_bb_rmsd") & (df_metrics["model"] == "M1_OptimizedGBDT")]
    assert len(bb) > 0, "Missing global BB RMSD evaluation"
    assert float(bb.iloc[0]["mae"]) < 0.80

    # Ca Displacement
    ca = df_metrics[(df_metrics["regime"] == "WT_Complex_HeldOut") & (df_metrics["target"] == "ca_displacement_aligned") & (df_metrics["model"] == "B2_ChemistryOnly")]
    assert len(ca) > 0, "Missing Ca displacement evaluation"
    assert float(ca.iloc[0]["mae"]) <= 0.25
    assert float(ca.iloc[0]["r2"]) >= 0.40
    assert float(ca.iloc[0]["pearson_r"]) >= 0.63

    # Internal deformation Router
    router = df_metrics[(df_metrics["regime"] == "WT_Complex_HeldOut") & (df_metrics["target"] == "internal_deformation_8A") & (df_metrics["model"] == "Model_R3_RegimeRouter")]
    assert len(router) > 0, "Missing internal deformation router evaluation"
    assert float(router.iloc[0]["mae"]) <= 0.68
    assert float(router.iloc[0]["r2"]) >= 0.54
    assert float(router.iloc[0]["pearson_r"]) >= 0.74

def test_uncertainty_calibration():
    df_unc = pd.read_csv(RESULTS_DIR / "canonical_phase2_uncertainty_metrics.csv")
    assert len(df_unc) > 0, "Empty uncertainty results table"
    
    # Verify that error reduces monotonically under selective prediction for key structural targets
    core_unc_targets = [
        "internal_deformation_8A", "contacts_lost", "contacts_gained", 
        "delta_contacts", "delta_hbonds", "hbonds_lost", "delta_bsa", 
        "interface_rmsd", "ca_displacement_aligned", "global_bb_rmsd"
    ]
    for target in core_unc_targets:
        sub = df_unc[(df_unc["target"] == target) & (df_unc["regime"] == "WT_Complex_HeldOut") & (~df_unc["model"].str.contains("Legacy", na=False))]
        if len(sub) > 0:
            for _, r in sub.iterrows():
                if pd.notnull(r["mae_50_coverage"]) and pd.notnull(r["mae_100_coverage"]) and r["mae_100_coverage"] > 0:
                    assert r["mae_50_coverage"] <= r["mae_100_coverage"], f"Selective prediction failed to reduce error for {target} ({r['model']})"
