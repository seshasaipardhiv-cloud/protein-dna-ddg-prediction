"""
test_repaired_structural_benchmark.py
Tests verifying the canonical repaired structural perturbation benchmark:
1. Deliverable existence and schema validation
2. Physical target arithmetic consistency (exact conservation)
3. Elimination of unphysical stoichiometric and coordinate outliers
4. Protection and non-regression of canonical protected baselines
5. Genuine out-of-sample performance improvements on weak targets
6. Zero-leakage governance and decoupling from delta-delta-G
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "structural"
DATA_DIR = PROJECT_ROOT / "data" / "structural"
DIAG_DIR = PROJECT_ROOT / "results" / "diagnostics"

def test_repaired_deliverables_exist():
    required_data = [
        DATA_DIR / "canonical_repaired_structural_targets_v2.parquet"
    ]
    required_results = [
        RESULTS_DIR / "canonical_repaired_per_target_metrics.csv",
        RESULTS_DIR / "canonical_repaired_model_comparison_table.csv",
        RESULTS_DIR / "canonical_repaired_model_comparison_table.md",
        RESULTS_DIR / "canonical_before_after_comparison_table.csv",
        RESULTS_DIR / "canonical_before_after_comparison_table.md",
        RESULTS_DIR / "canonical_repaired_uncertainty_metrics.csv",
        RESULTS_DIR / "target_repair_audit_summary.csv",
        RESULTS_DIR / "canonical_oof_predictions_v2.parquet"
    ]
    required_diagnostics = [
        DIAG_DIR / "fig01_repaired_hbonds_diagnostics.png",
        DIAG_DIR / "fig02_repaired_contacts_diagnostics.png",
        DIAG_DIR / "fig03_bsa_divergence_resolution.png",
        DIAG_DIR / "fig04_interface_rmsd_correction.png",
        DIAG_DIR / "fig05_contact_remodeling_pr_curves.png",
        DIAG_DIR / "fig06_uncertainty_risk_coverage.png"
    ]
    for p in required_data + required_results + required_diagnostics:
        assert p.exists(), f"Missing required deliverable: {p}"

def test_target_arithmetic_consistency():
    df = pd.read_parquet(DATA_DIR / "canonical_repaired_structural_targets_v2.parquet")
    assert len(df) == 303, f"Expected 303 pairs, got {len(df)}"

    # Exact physical arithmetic conservation
    delta_c_diff = df["TARGET_delta_contacts_repaired"] - (df["TARGET_contacts_gained_repaired"] - df["TARGET_contacts_lost_repaired"])
    assert (delta_c_diff.abs() < 1e-5).all(), "Delta contacts arithmetic conservation failed!"

    delta_hb_diff = df["TARGET_delta_hbonds_repaired"] - (df["TARGET_hbonds_gained_repaired"] - df["TARGET_hbonds_lost_repaired"])
    assert (delta_hb_diff.abs() < 1e-5).all(), "Delta HBonds arithmetic conservation failed!"

    # No NaN in repaired targets
    core_cols = [
        "TARGET_delta_contacts_repaired", "TARGET_contacts_lost_repaired", "TARGET_contacts_gained_repaired",
        "TARGET_delta_hbonds_repaired", "TARGET_hbonds_lost_repaired", "TARGET_hbonds_gained_repaired",
        "TARGET_delta_bsa_repaired", "TARGET_interface_rmsd_repaired", "TARGET_global_bb_rmsd_verified"
    ]
    for c in core_cols:
        assert df[c].isna().sum() == 0, f"Found NaN values in repaired target {c}"

def test_elimination_of_unphysical_outliers():
    df = pd.read_parquet(DATA_DIR / "canonical_repaired_structural_targets_v2.parquet")

    # BSA: Mapped interface eliminates the +80,000 A^2 stoichiometry outlier
    assert df["TARGET_delta_bsa_repaired"].abs().max() < 3000.0, "Delta BSA outlier > 3000 A^2 detected!"
    assert df["TARGET_delta_bsa_repaired"].std() < 500.0, "Delta BSA standard deviation excessive!"

    # Interface RMSD: Correct moving chain frame eliminates 96.5 A chain-mismatch artifact
    assert df["TARGET_interface_rmsd_repaired"].max() < 20.0, "Interface RMSD > 20 A detected!"
    assert df["TARGET_interface_rmsd_repaired"].median() < 0.60, f"Interface RMSD median should be sub-angstrom, got {df['TARGET_interface_rmsd_repaired'].median()}"

    # Hydrogen Bonds: Clean spatial matching eliminates 83 and 152 spurious counts
    assert df["TARGET_hbonds_lost_repaired"].max() <= 35.0, "HBonds lost count > 35 detected!"
    assert df["TARGET_hbonds_gained_repaired"].max() <= 15.0, "HBonds gained count > 15 detected!"
    assert df["TARGET_hbonds_lost_repaired"].mean() < 6.0, "HBonds lost mean should be < 6"
    assert df["TARGET_hbonds_gained_repaired"].mean() < 4.0, "HBonds gained mean should be < 4"

def test_protected_targets_preservation():
    df_metrics = pd.read_csv(RESULTS_DIR / "canonical_repaired_per_target_metrics.csv")
    df_edge = pd.read_csv(RESULTS_DIR / "canonical_edge_remodeling_metrics.csv")

    # 1. Global backbone RMSD
    bb_sub = df_metrics[(df_metrics["regime"] == "WT_Complex_HeldOut") & (df_metrics["target"] == "global_bb_rmsd") & (df_metrics["model"] == "M1_OptimizedGBDT")]
    assert len(bb_sub) > 0, "Missing global backbone RMSD M1 evaluation"
    assert float(bb_sub.iloc[0]["mae"]) < 0.80

    # 2. Interface Edge Remodeling (Contact Loss AUROC >= 0.91, AUPRC >= 0.69)
    g4_loss = df_edge[df_edge["model_name"] == "Edge_Loss_Model_G4_Deep"]
    assert len(g4_loss) > 0, "Missing G4 edge loss evaluation"
    assert float(g4_loss.iloc[0]["AUROC"]) >= 0.919
    assert float(g4_loss.iloc[0]["AUPRC"]) >= 0.695

    # 3. Internal Deformation Router (WT R2 >= 0.54, Pearson >= 0.74)
    r3_sub = df_metrics[(df_metrics["regime"] == "WT_Complex_HeldOut") & (df_metrics["target"] == "internal_deformation_8A") & (df_metrics["model"] == "Model_R3_RegimeRouter")]
    assert len(r3_sub) > 0, "Missing R3 internal deformation evaluation"
    assert float(r3_sub.iloc[0]["r2"]) >= 0.54
    assert float(r3_sub.iloc[0]["pearson_r"]) >= 0.74

def test_genuine_out_of_sample_improvement():
    df_ba = pd.read_csv(RESULTS_DIR / "canonical_before_after_comparison_table.csv")

    # Priority 1: HBonds Lost
    hl_row = df_ba[(df_ba["Regime"] == "WT_Complex_HeldOut") & (df_ba["Target"] == "hbonds_lost")].iloc[0]
    assert float(hl_row["Repaired_MAE"]) < 3.0, f"Expected repaired hbonds_lost MAE < 3.0, got {hl_row['Repaired_MAE']}"
    assert float(hl_row["Repaired_R2"]) > 0.20, f"Expected repaired hbonds_lost R2 > 0.20, got {hl_row['Repaired_R2']}"
    assert float(hl_row["MAE_Reduction_pct"]) > 70.0, "Expected >70% error reduction on hbonds_lost"

    # Priority 1: HBonds Gained
    hg_row = df_ba[(df_ba["Regime"] == "WT_Complex_HeldOut") & (df_ba["Target"] == "hbonds_gained")].iloc[0]
    assert float(hg_row["Repaired_MAE"]) < 2.0, f"Expected repaired hbonds_gained MAE < 2.0, got {hg_row['Repaired_MAE']}"
    assert float(hg_row["MAE_Reduction_pct"]) > 80.0, "Expected >80% error reduction on hbonds_gained"

    # Priority 1: Net Delta HBonds
    hd_row = df_ba[(df_ba["Regime"] == "WT_Complex_HeldOut") & (df_ba["Target"] == "delta_hbonds")].iloc[0]
    assert float(hd_row["Repaired_MAE"]) < 3.0, f"Expected delta_hbonds MAE < 3.0, got {hd_row['Repaired_MAE']}"
    assert float(hd_row["Repaired_R2"]) > 0.10, f"Expected delta_hbonds R2 > 0.10, got {hd_row['Repaired_R2']}"

    # Priority 4: Interface RMSD
    if_row = df_ba[(df_ba["Regime"] == "WT_Complex_HeldOut") & (df_ba["Target"] == "interface_rmsd")].iloc[0]
    assert float(if_row["Repaired_MAE"]) < 1.0, f"Expected interface_rmsd MAE < 1.0 A, got {if_row['Repaired_MAE']}"
    assert float(if_row["MAE_Reduction_pct"]) > 90.0, "Expected >90% error reduction on interface_rmsd"

def test_no_ddg_in_repaired_structural_targets():
    df_metrics = pd.read_csv(RESULTS_DIR / "canonical_repaired_per_target_metrics.csv")
    for t in df_metrics["target"].unique():
        assert "ddg" not in t.lower()
        assert "affinity" not in t.lower()
        assert "free_energy" not in t.lower()
