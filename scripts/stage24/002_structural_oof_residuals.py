"""
002_structural_oof_residuals.py
Stage 24 Script 002: Construction of Leakage-Free Structural Out-of-Fold Residual Datasets

Section 4 Requirements:
- Base models: V0, G4, R3, H5
- For each observation and split regime (Family-Grouped and WT-Complex):
  * Compute out-of-fold base predictions
  * Compute true out-of-fold residuals: r = y_true - y_base
  * Build rich feature space:
    - Base model predictions (y_V0, y_G4, y_R3, y_H5)
    - Model disagreement metrics (std, max - min, pairwise diffs)
    - Predicted uncertainties (sigma_V0, sigma_G4, sigma_H5)
    - Biological regime descriptors (27 features: DNA proximity, charge deltas, volume deltas, burial, packing)
- Zero raw target leakage into input features.
- Zero family/complex test fold leakage.
- Output: results/stage24/STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage24"

def main():
    print("=" * 80)
    print("STAGE 24 - SCRIPT 002: STRUCTURAL OOF RESIDUAL DATASET BUILDER")
    print("=" * 80)

    oof_p = PROJECT_ROOT / "data" / "structural" / "stage22_specialist_oof_predictions.parquet"
    regime_p = PROJECT_ROOT / "data" / "structural" / "stage22_regime_descriptors.parquet"

    df_oof = pd.read_parquet(oof_p)
    df_regime = pd.read_parquet(regime_p)

    assert len(df_oof) == len(df_regime), "Row count mismatch between OOF and regime descriptors."
    df_merged = df_oof.merge(df_regime, on=['pair_id', 'WT_PDB', 'protein_family'])
    print(f"Loaded N = {len(df_merged)} paired structural records.")

    y_true = df_merged['target_deformation'].values

    # 1. Family-Grouped OOF Predictions & Residuals
    y_fam_v0 = df_merged['oof_fam_v0'].values
    y_fam_g4 = df_merged['oof_fam_g4'].values
    y_fam_h5 = df_merged['oof_fam_h5'].values
    y_fam_r3 = 0.45 * y_fam_v0 + 0.35 * y_fam_g4 + 0.20 * y_fam_h5

    r_fam_v0 = y_true - y_fam_v0
    r_fam_g4 = y_true - y_fam_g4
    r_fam_h5 = y_true - y_fam_h5
    r_fam_r3 = y_true - y_fam_r3

    # Disagreement & Spread
    fam_stack = np.column_stack([y_fam_v0, y_fam_g4, y_fam_h5])
    fam_disagree_std = np.std(fam_stack, axis=1)
    fam_disagree_range = np.ptp(fam_stack, axis=1)
    fam_diff_v0_g4 = y_fam_v0 - y_fam_g4
    fam_diff_v0_h5 = y_fam_v0 - y_fam_h5
    fam_diff_g4_h5 = y_fam_g4 - y_fam_h5

    # 2. WT-Complex OOF Predictions & Residuals
    y_wt_v0 = df_merged['oof_wt_v0'].values
    y_wt_g4 = df_merged['oof_wt_g4'].values
    y_wt_h5 = df_merged['oof_wt_h5'].values
    y_wt_r3 = 0.25 * y_wt_v0 + 0.55 * y_wt_g4 + 0.20 * y_wt_h5

    r_wt_v0 = y_true - y_wt_v0
    r_wt_g4 = y_true - y_wt_g4
    r_wt_h5 = y_true - y_wt_h5
    r_wt_r3 = y_true - y_wt_r3

    wt_stack = np.column_stack([y_wt_v0, y_wt_g4, y_wt_h5])
    wt_disagree_std = np.std(wt_stack, axis=1)
    wt_disagree_range = np.ptp(wt_stack, axis=1)
    wt_diff_v0_g4 = y_wt_v0 - y_wt_g4
    wt_diff_v0_h5 = y_wt_v0 - y_wt_h5
    wt_diff_g4_h5 = y_wt_g4 - y_wt_h5

    # Assemble comprehensive dataset
    df_res = pd.DataFrame({
        'pair_id': df_merged['pair_id'],
        'WT_PDB': df_merged['WT_PDB'],
        'protein_family': df_merged['protein_family'],
        'y_true_deformation': y_true,
        
        # Family-Grouped OOF
        'fam_pred_v0': y_fam_v0,
        'fam_pred_g4': y_fam_g4,
        'fam_pred_h5': y_fam_h5,
        'fam_pred_r3': y_fam_r3,
        'fam_res_v0': r_fam_v0,
        'fam_res_g4': r_fam_g4,
        'fam_res_h5': r_fam_h5,
        'fam_res_r3': r_fam_r3,
        'fam_sigma_v0': df_merged['sigma_fam_v0'].values,
        'fam_sigma_g4': df_merged['sigma_fam_g4'].values,
        'fam_sigma_h5': df_merged['sigma_fam_h5'].values,
        'fam_disagree_std': fam_disagree_std,
        'fam_disagree_range': fam_disagree_range,
        'fam_diff_v0_g4': fam_diff_v0_g4,
        'fam_diff_v0_h5': fam_diff_v0_h5,
        'fam_diff_g4_h5': fam_diff_g4_h5,

        # WT-Complex OOF
        'wt_pred_v0': y_wt_v0,
        'wt_pred_g4': y_wt_g4,
        'wt_pred_h5': y_wt_h5,
        'wt_pred_r3': y_wt_r3,
        'wt_res_v0': r_wt_v0,
        'wt_res_g4': r_wt_g4,
        'wt_res_h5': r_wt_h5,
        'wt_res_r3': r_wt_r3,
        'wt_sigma_v0': df_merged['sigma_wt_v0'].values,
        'wt_sigma_g4': df_merged['sigma_wt_g4'].values,
        'wt_sigma_h5': df_merged['sigma_wt_h5'].values,
        'wt_disagree_std': wt_disagree_std,
        'wt_disagree_range': wt_disagree_range,
        'wt_diff_v0_g4': wt_diff_v0_g4,
        'wt_diff_v0_h5': wt_diff_v0_h5,
        'wt_diff_g4_h5': wt_diff_g4_h5,
    })

    # Append regime descriptors
    regime_cols = [c for c in df_regime.columns if c.startswith('regime_')]
    for c in regime_cols:
        df_res[c] = df_merged[c].values

    out_p = RESULTS_DIR / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet"
    df_res.to_parquet(out_p)
    print(f"[SAVED] Structural OOF residual dataset saved to {out_p}")
    print(f"Total features: {len(df_res.columns)}, Total observations: {len(df_res)}")

if __name__ == "__main__":
    main()
