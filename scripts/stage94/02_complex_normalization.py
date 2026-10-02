"""
Stage 94 - Script 02: Complex-Relative Normalization & Dimensionless Transport
Author: Antigravity AI
Date: October 2026

Mission:
Compute scale-free, complex-relative quantities (z-scores, MAD-normalized deviations, percentiles)
for key physical mechanism features to prevent cross-complex energy scale mismatch:
- z_local = (x - median_complex) / (mad_complex + eps)
- percentile_complex = rank / N_complex
- relative_ratio = x / (max_complex + eps)
"""

import os
import numpy as np
import pandas as pd

def compute_complex_relative_features(df):
    norm_features = [
        "buried_volume_loss",
        "cavity_destabilization_proxy",
        "packing_deficit_ratio",
        "base_contact_loss_proxy",
        "base_contact_density",
        "total_base_contacts",
        "phosphate_proximity_score",
        "dna_proximity_score",
        "debye_huckel_dna_field",
        "delta_elec_dna_field",
        "total_hbond_loss",
        "structural_coupling_score",
        "delta_sasa",
        "close_contact_crowding"
    ]
    
    # Global fallbacks for singletons
    global_medians = {f: df[f].median() for f in norm_features}
    global_mads = {f: np.median(np.abs(df[f] - global_medians[f])) + 1e-4 for f in norm_features}
    
    new_cols = {}
    for f in norm_features:
        new_cols[f"z_{f}"] = np.zeros(len(df), dtype=float)
        new_cols[f"pct_{f}"] = np.zeros(len(df), dtype=float)
        new_cols[f"ratio_{f}"] = np.zeros(len(df), dtype=float)
        
    for comp_id, group in df.groupby("complex_id"):
        idx = group.index
        n_c = len(group)
        
        for f in norm_features:
            vals = group[f].values
            if n_c > 1:
                med = np.median(vals)
                mad = np.median(np.abs(vals - med))
                if mad < 1e-4:
                    mad = np.std(vals) + 1e-4
                max_val = np.max(np.abs(vals)) + 1e-4
                ranks = vals.argsort().argsort() / float(n_c - 1) if n_c > 1 else np.full(n_c, 0.5)
            else:
                med = global_medians[f]
                mad = global_mads[f]
                max_val = np.abs(vals[0]) + 1e-4
                ranks = np.array([0.5])
                
            z = (vals - med) / mad
            ratio = vals / max_val
            
            new_cols[f"z_{f}"][idx] = np.clip(z, -4.0, 4.0)
            new_cols[f"pct_{f}"][idx] = ranks
            new_cols[f"ratio_{f}"][idx] = np.clip(ratio, -2.0, 2.0)
            
    for col_name, arr in new_cols.items():
        df[col_name] = arr
        
    return df

def main():
    print("=" * 80)
    print("STAGE 94 - STEP 02: COMPLEX-RELATIVE NORMALIZATION")
    print("=" * 80)
    
    in_path = "results/stage94/stage94_raw_features.parquet"
    assert os.path.exists(in_path), f"Missing {in_path}"
    df = pd.read_parquet(in_path)
    print(f"Loaded feature bank: {df.shape}")
    
    df_norm = compute_complex_relative_features(df)
    
    out_path = "results/stage94/stage94_normalized_features.parquet"
    df_norm.to_parquet(out_path, index=False)
    print(f"Saved complex-normalized feature bank: {df_norm.shape} -> {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
