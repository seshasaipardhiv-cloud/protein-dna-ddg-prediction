"""
Stage 93 — Step 2: Mechanism Residual Audit (Descriptive Analysis)
==================================================================
Performs a rigorous biophysical error audit on the Development Cohort (N=1180) BEFORE any ML fitting:
  - Analyzes the Stage 76 residuals stratified by Mechanism Family:
      1. Direct Base Readout
      2. Phosphate Contact
      3. Electrostatic Perturbation
      4. Packing / Cavity Creation
      5. Steric Disruption
      6. Structural Coupling
      7. Non-Interface
  - Evaluates residual distributions across:
      - DNA distance bins (0-3 A, 3-5 A, 5-8 A, >8 A)
      - Interface vs Non-Interface
      - Burial bins (Exposed, Partially Buried, Buried Core)
      - Charge-change classes (Charge Loss, Neutral, Charge Gain, Polyanion Insertion)
      - Volume change classes (Severe Truncation, Small Truncation, Neutral, Bulk Increase)

Outputs:
  results/stage93/STAGE93_MECHANISM_AUDIT.csv
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

def compute_group_metrics(subset, name, category, feature_col=None):
    res = subset['residual_s76'].values
    yt = subset['y_true'].values
    yp = subset['y_stage76'].values
    n = len(subset)
    if n == 0:
        return None
        
    sse = float(np.sum(res**2))
    sst = float(np.sum((yt - np.mean(yt))**2)) if n > 1 else 0.0
    rmse = float(np.sqrt(np.mean(res**2)))
    mae = float(np.mean(np.abs(res)))
    mean_res = float(np.mean(res))
    med_res = float(np.median(res))
    std_res = float(np.std(res))
    
    frac_neg_tail = float(np.mean(res <= -2.0))
    frac_extreme = float(np.mean(np.abs(res) >= 3.0))
    
    pr = sr = 0.0
    if feature_col and feature_col in subset.columns and n >= 5:
        fval = subset[feature_col].values
        if fval.std() > 1e-6 and res.std() > 1e-6:
            pr, _ = pearsonr(fval, res)
            sr, _ = spearmanr(fval, res)
            
    return {
        'Category': category,
        'Stratum_or_Mechanism': name,
        'N': n,
        'Percent_Cohort': round(n / 1180.0 * 100, 2),
        'Mean_Residual': round(mean_res, 4),
        'Median_Residual': round(med_res, 4),
        'Std_Residual': round(std_res, 4),
        'SSE': round(sse, 4),
        'Percent_Total_SSE': round(sse / 1281.9364 * 100, 2),
        'RMSE': round(rmse, 4),
        'MAE': round(mae, 4),
        'Frac_Residual_le_minus2': round(frac_neg_tail, 4),
        'Frac_Abs_Residual_ge_3': round(frac_extreme, 4),
        'Key_Feature_Pearson_r': round(float(pr), 4),
        'Key_Feature_Spearman_rho': round(float(sr), 4)
    }

def main():
    print("=" * 80)
    print("STAGE 93: STEP 2 — MECHANISM RESIDUAL AUDIT (DESCRIPTIVE PRE-ML)")
    print("=" * 80)
    os.makedirs("results/stage93", exist_ok=True)
    
    df = pd.read_parquet("results/stage93/STAGE93_MECHANISM_TABLE.parquet")
    assert len(df) == 1180, f"Expected 1180 rows, got {len(df)}"
    
    audit_rows = []
    
    # ── 1. Overall Baseline Reference ──────────────────────────────────────────
    m_all = compute_group_metrics(df, "Overall Development Cohort", "Reference", feature_col="min_phosphate_dist")
    audit_rows.append(m_all)
    
    # ── 2. Mechanism Families ──────────────────────────────────────────────────
    mechanisms = [
        ("Direct Base Readout", df[df['mech_base_readout'] == 1], "dna_heavy_within_3_5A"),
        ("Phosphate Contact", df[df['mech_phosphate_contact'] == 1], "min_phosphate_dist"),
        ("Electrostatic Perturbation", df[df['mech_electrostatic'] == 1], "delta_elec_dna_field"),
        ("Packing / Cavity Creation", df[df['mech_packing_cavity'] == 1], "buried_volume_loss"),
        ("Steric Disruption", df[df['mech_steric_disruption'] == 1], "bulk_increase_in_core"),
        ("Structural Coupling", df[df['mech_structural_coupling'] == 1], "structural_coupling_score"),
        ("Non-Interface Mutations", df[df['mech_non_interface'] == 1], "burial_frac")
    ]
    
    for name, sub, fcol in mechanisms:
        row = compute_group_metrics(sub, name, "Mechanism_Family", feature_col=fcol)
        if row: audit_rows.append(row)
        
    # ── 3. DNA Distance Bins ───────────────────────────────────────────────────
    # Use min of phosphate and base dist
    min_dna_d = np.minimum(df['min_phosphate_dist'].values, df['min_base_dist'].values)
    df['min_overall_dna_dist'] = min_dna_d
    
    dist_bins = [
        ("0 - 3.0 A (Direct Contact)", df[df['min_overall_dna_dist'] <= 3.0], "dna_heavy_within_3A"),
        ("3.0 - 5.0 A (Interface Shell)", df[(df['min_overall_dna_dist'] > 3.0) & (df['min_overall_dna_dist'] <= 5.0)], "debye_huckel_dna_field"),
        ("5.0 - 8.0 A (Proximal)", df[(df['min_overall_dna_dist'] > 5.0) & (df['min_overall_dna_dist'] <= 8.0)], "debye_huckel_dna_field"),
        ("> 8.0 A (Distal)", df[df['min_overall_dna_dist'] > 8.0], "burial_frac")
    ]
    
    for name, sub, fcol in dist_bins:
        row = compute_group_metrics(sub, name, "DNA_Distance_Bin", feature_col=fcol)
        if row: audit_rows.append(row)
        
    # ── 4. Interface vs Non-Interface ──────────────────────────────────────────
    iface_bins = [
        ("Interface (d <= 5.0 A)", df[df['min_overall_dna_dist'] <= 5.0], "delta_elec_dna_field"),
        ("Non-Interface (d > 5.0 A)", df[df['min_overall_dna_dist'] > 5.0], "burial_frac")
    ]
    for name, sub, fcol in iface_bins:
        row = compute_group_metrics(sub, name, "Interface_Definition", feature_col=fcol)
        if row: audit_rows.append(row)
        
    # ── 5. Burial Bins ─────────────────────────────────────────────────────────
    burial_bins = [
        ("Exposed (burial < 0.25)", df[df['burial_frac'] < 0.25], "delta_volume"),
        ("Partially Buried (0.25 <= burial < 0.50)", df[(df['burial_frac'] >= 0.25) & (df['burial_frac'] < 0.50)], "buried_volume_loss"),
        ("Buried Core (burial >= 0.50)", df[df['burial_frac'] >= 0.50], "buried_volume_loss")
    ]
    for name, sub, fcol in burial_bins:
        row = compute_group_metrics(sub, name, "Burial_Bin", feature_col=fcol)
        if row: audit_rows.append(row)
        
    # ── 6. Charge Change Classes ───────────────────────────────────────────────
    charge_bins = [
        ("Negative Insertion (dq < 0, Mut=D/E)", df[(df['delta_charge'] < 0) & (df['mutant'].isin(['D', 'E']))], "debye_huckel_dna_field"),
        ("Positive Destruction (dq < 0, WT=R/K)", df[(df['delta_charge'] < 0) & (df['wild_type'].isin(['R', 'K']))], "min_phosphate_dist"),
        ("Neutral (dq == 0)", df[df['delta_charge'] == 0.0], "delta_volume"),
        ("Positive Gain (dq > 0, Mut=R/K)", df[(df['delta_charge'] > 0) & (df['mutant'].isin(['R', 'K']))], "min_phosphate_dist"),
        ("Negative Relief (dq > 0, WT=D/E)", df[(df['delta_charge'] > 0) & (df['wild_type'].isin(['D', 'E']))], "min_phosphate_dist")
    ]
    for name, sub, fcol in charge_bins:
        row = compute_group_metrics(sub, name, "Charge_Change_Class", feature_col=fcol)
        if row: audit_rows.append(row)
        
    # ── 7. Volume Change Classes ───────────────────────────────────────────────
    vol_bins = [
        ("Severe Truncation (dv < -60 A^3)", df[df['delta_volume'] < -60.0], "buried_volume_loss"),
        ("Moderate Truncation (-60 <= dv < -20 A^3)", df[(df['delta_volume'] >= -60.0) & (df['delta_volume'] < -20.0)], "buried_volume_loss"),
        ("Near Neutral (-20 <= dv <= +20 A^3)", df[(df['delta_volume'] >= -20.0) & (df['delta_volume'] <= 20.0)], "delta_charge"),
        ("Bulk Increase (dv > +20 A^3)", df[df['delta_volume'] > 20.0], "bulk_increase_in_core")
    ]
    for name, sub, fcol in vol_bins:
        row = compute_group_metrics(sub, name, "Volume_Change_Class", feature_col=fcol)
        if row: audit_rows.append(row)
        
    df_audit = pd.DataFrame(audit_rows)
    out_csv = "results/stage93/STAGE93_MECHANISM_AUDIT.csv"
    df_audit.to_csv(out_csv, index=False)
    
    print("\n" + "=" * 80)
    print("STAGE 93 MECHANISM RESIDUAL AUDIT SUMMARY (TOP STRATA BY SSE CONCENTRATION)")
    print("=" * 80)
    print(df_audit[['Category', 'Stratum_or_Mechanism', 'N', 'Percent_Cohort', 'SSE', 'Percent_Total_SSE', 'RMSE', 'Frac_Residual_le_minus2']].to_string())
    print(f"\n[SAVED] Mechanism Residual Audit table saved to: {out_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
