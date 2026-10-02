#!/usr/bin/env python3
"""
STAGE 99 - SCRIPT 18: TARGET DOMAIN DIAGNOSTICS & BENCHMARK MANIFOLD COVERAGE
Author: Antigravity AI
Date: October 2026

Mission:
Compare Development (N = 1,180) vs Benchmark (N = 976, unlabeled) conformational manifold coverage:
  - Strict Clean-Room Lockbox Protocol: ZERO access to benchmark labels. Unlabeled structural features only.
  - Physical Ensemble Dimensions:
      1. Ensemble RMSD Diversity
      2. Hydration Shell Variability
      3. DNA Flexibility (Groove & Roll Variance)
      4. Conformational Entropy Proxy (S_chi, S_DNA)
      5. Allosteric Ensemble Propagation
      6. Conformational Population Shift (Base Distance, SASA)
      7. Ensemble Quality / Uncertainty Score (Q_ensemble)
  - Quantitative Domain Diagnostics:
      * Kolmogorov-Smirnov distance (D_KS) and p-value
      * 1D Wasserstein distance (W_1)
      * Domain overlap ratio & coverage

Output:
  - results/stage99/STAGE99_TARGET_DOMAIN_DIAGNOSTICS.csv
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

def main():
    print("=" * 80)
    print("STAGE 99 - SCRIPT 18: TARGET DOMAIN DIAGNOSTICS (UNLABELED)")
    print("=" * 80)
    
    op_path = "results/stage99/STAGE99_THERMODYNAMIC_OPERATORS.parquet"
    assert os.path.exists(op_path), f"Missing {op_path}"
    df_all = pd.read_parquet(op_path)
    
    dev_mask = (df_all["cohort"] == "DEVELOPMENT").values
    bm_mask = (df_all["cohort"] == "BENCHMARK").values
    
    df_dev = df_all.loc[dev_mask].copy().reset_index(drop=True)
    df_bm = df_all.loc[bm_mask].copy().reset_index(drop=True)
    
    assert len(df_dev) == 1180, f"Expected 1180 dev rows, got {len(df_dev)}"
    assert len(df_bm) == 976, f"Expected 976 benchmark rows, got {len(df_bm)}"
    print(f"Comparing Development (N={len(df_dev)}) vs Benchmark (N={len(df_bm)}, unlabeled)...")
    
    features_to_compare = [
        ("ctx_pop_wt_rmsd_diversity", "Ensemble RMSD Diversity (A)"),
        ("trans_delta_pop_rmsd_diversity", "Transition RMSD Diversity (A)"),
        ("trans_delta_ens_water_mean", "Dynamic Hydration Mean Shift"),
        ("trans_delta_ens_water_var", "Dynamic Hydration Variance Shift"),
        ("trans_delta_dna_ens_mean_groove", "DNA Groove Width Shift (A)"),
        ("trans_delta_dna_ens_var_groove", "DNA Groove Variance Shift"),
        ("trans_delta_entropy_s_chi", "Sidechain Torsional Entropy (kcal/mol)"),
        ("trans_delta_entropy_s_dna_total", "DNA Conformational Entropy (kcal/mol)"),
        ("trans_delta_allosteric_ens_mean_impact", "Dynamic Allosteric Network Impact"),
        ("ctx_allosteric_ens_p_long_range", "Long-Range Response Probability"),
        ("trans_delta_pop_mean_base_dist", "Interface Base Distance Shift (A)"),
        ("trans_delta_pop_mean_sasa", "SASA Population Shift (A^2)"),
        ("ctx_qc_q_ensemble", "Ensemble Quality Score Q_ensemble")
    ]
    
    records = []
    for col, desc in features_to_compare:
        if col not in df_all.columns:
            continue
        v_dev = df_dev[col].values
        v_bm = df_bm[col].values
        
        ks_res = ks_2samp(v_dev, v_bm)
        w1 = wasserstein_distance(v_dev, v_bm)
        
        # Overlap coefficient: area of overlap of histograms
        bins = np.linspace(min(np.min(v_dev), np.min(v_bm)), max(np.max(v_dev), np.max(v_bm)), 30)
        h_dev, _ = np.histogram(v_dev, bins=bins, density=True)
        h_bm, _ = np.histogram(v_bm, bins=bins, density=True)
        overlap = np.sum(np.minimum(h_dev, h_bm)) * (bins[1] - bins[0])
        overlap = float(np.clip(overlap, 0.0, 1.0))
        
        records.append({
            "Feature": col,
            "Description": desc,
            "Dev Mean": float(np.mean(v_dev)),
            "Dev Std": float(np.std(v_dev)),
            "Benchmark Mean": float(np.mean(v_bm)),
            "Benchmark Std": float(np.std(v_bm)),
            "KS Distance (D_KS)": float(ks_res.statistic),
            "KS p-value": float(ks_res.pvalue),
            "Wasserstein-1 (W_1)": float(w1),
            "Manifold Overlap": overlap
        })
        
    df_diag = pd.DataFrame(records)
    out_path = "results/stage99/STAGE99_TARGET_DOMAIN_DIAGNOSTICS.csv"
    df_diag.to_csv(out_path, index=False)
    
    print("\nTarget Domain Diagnostics Table (Dev vs Benchmark):")
    print(df_diag.to_string(index=False))
    print(f"\nMean Manifold Overlap: {df_diag['Manifold Overlap'].mean():.4f}")
    print(f"Mean Wasserstein-1 Distance: {df_diag['Wasserstein-1 (W_1)'].mean():.4f}")
    print(f"Saved diagnostics to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
