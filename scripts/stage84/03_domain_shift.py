"""
Stage 84 - Script 03: Target-Domain Structural Adaptation & Density Reweighting
Implements Parts 7 & 8:
  - Quantifies domain distribution shift between Source (Dev) and Target (Benchmark):
      * Feature mean shift (Standardized Mean Difference)
      * Covariance shift / Frobenius distance
      * Archetype distribution shift
  - Estimates target-domain density ratio w_domain(X) = p_target(X) / p_source(X)
  - Computes effective sample size ESS and bounds weights to prevent instability
Outputs:
  results/stage84/STAGE84_DOMAIN_SHIFT.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

def main():
    print("=== Stage 84 - Step 03: Target-Domain Structural Adaptation ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Structural Features across Dev and Benchmark
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_dna = pd.read_csv("results/stage79/STAGE79_DNA_DYNAMIC_FEATURES.csv")
    df_hyd = pd.read_csv("results/stage79/STAGE79_HYDRATION_FEATURES.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    
    # Merge master structural features (purely structural, no target labels)
    df = pd.merge(df_dyn, df_thermo[['entry_idx', 'split', 'delta_e_vdw', 'delta_e_coul', 'delta_e_solvation', 'delta_e_dna_deformation', 'delta_e_raw_to_relaxed']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_dna[['entry_idx', 'split', 'delta_dna_response', 'phosphate_displacement_mean']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_hyd[['entry_idx', 'split', 'delta_hydration_relaxed', 'hydration_relaxation_reorg']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_arch[['entry_idx', 'split', 'archetype_id']], on=['entry_idx', 'split'])
    
    struct_cols = [
        'rmsd_raw_relaxed', 'structural_relaxation_intensity', 'contact_occupancy_wt',
        'ensemble_mean_disp', 'ensemble_var_disp', 'clash_relief',
        'delta_e_vdw', 'delta_e_coul', 'delta_e_solvation', 'delta_e_dna_deformation', 'delta_e_raw_to_relaxed',
        'delta_dna_response', 'phosphate_displacement_mean',
        'delta_hydration_relaxed', 'hydration_relaxation_reorg'
    ]
    
    df_source = df[df['split'] == 'development'].copy().reset_index(drop=True)
    df_target = df[df['split'] == 'benchmark'].copy().reset_index(drop=True)
    
    n_source = len(df_source)
    n_target = len(df_target)
    print(f"  Source Domain (Non-Benchmark Development): N={n_source}")
    print(f"  Target Domain (Unlabeled Benchmark):       N={n_target}")
    
    X_source = df_source[struct_cols].fillna(0.0).values
    X_target = df_target[struct_cols].fillna(0.0).values
    
    # 2. Compute Feature Mean Shift (Standardized Mean Difference SMD)
    mean_source = np.mean(X_source, axis=0)
    std_source = np.std(X_source, axis=0) + 1e-6
    mean_target = np.mean(X_target, axis=0)
    std_target = np.std(X_target, axis=0) + 1e-6
    
    pooled_std = np.sqrt(0.5 * (std_source ** 2 + std_target ** 2))
    smd = (mean_target - mean_source) / pooled_std
    
    print("\n  " + "="*75)
    print("  STRUCTURAL DOMAIN SHIFT ANALYSIS (STANDARDIZED MEAN DIFFERENCE)")
    print("  " + "="*75)
    print(f"  {'Feature Name':32s} | {'Source Mean':12s} | {'Target Mean':12s} | {'SMD':8s}")
    print("  " + "-"*75)
    for col_name, ms, mt, d in zip(struct_cols, mean_source, mean_target, smd):
        print(f"  {col_name:32s} | {ms:12.4f} | {mt:12.4f} | {d:+8.4f}")
    print("  " + "="*75)
    
    # 3. Covariance Shift & Frobenius Alignment
    cov_source = np.cov(X_source, rowvar=False)
    cov_target = np.cov(X_target, rowvar=False)
    frobenius_cov_dist = float(np.linalg.norm(cov_target - cov_source, 'fro'))
    print(f"\n  Covariance Frobenius Distance: {frobenius_cov_dist:.4f}")
    
    # 4. Target-Domain Density Ratio Estimation (Part 8)
    # Estimate p_target(X) / p_source(X) via probabilistic domain classifier
    X_combined = np.vstack([X_source, X_target])
    y_domain = np.concatenate([np.zeros(n_source), np.ones(n_target)])
    
    scaler = StandardScaler()
    X_comb_sc = scaler.fit_transform(X_combined)
    
    # L2-regularized logistic domain classifier
    clf = LogisticRegression(C=0.1, max_iter=500, random_state=42)
    clf.fit(X_comb_sc, y_domain)
    
    # Pr(Target | X)
    p_target_given_x = clf.predict_proba(X_comb_sc)[:, 1]
    
    # Density ratio: w(X) = (p_target_given_x / (1 - p_target_given_x)) * (n_source / n_target)
    # Clip to prevent unstable high weights (Part 8)
    odds = p_target_given_x / (1.0 - p_target_given_x + 1e-8)
    raw_weights = odds * (n_source / n_target)
    
    # Bounded stabilization
    w_source = np.clip(raw_weights[:n_source], 0.1, 4.0)
    w_target = np.clip(raw_weights[n_source:], 0.1, 4.0)
    
    # Normalize source weights to mean 1.0
    w_source = w_source / np.mean(w_source)
    
    # Effective Sample Size: ESS = (sum w)^2 / sum(w^2)
    ess = float((np.sum(w_source) ** 2) / np.sum(w_source ** 2))
    ess_pct = (ess / n_source) * 100.0
    
    print("\n  DENSITY REWEIGHTING METRICS (SOURCE DOMAIN):")
    print(f"    Effective Sample Size (ESS): {ess:.1f} / {n_source} ({ess_pct:.1f}%)")
    print(f"    Weight Min / Mean / Max:    {np.min(w_source):.4f} / {np.mean(w_source):.4f} / {np.max(w_source):.4f}")
    
    # 5. Save Results
    df_source['domain_weight'] = w_source
    df_target['domain_weight'] = w_target
    
    df_out = pd.concat([
        df_source[['entry_idx', 'split', 'mutation_key', 'complex_id', 'pdb_id', 'domain_weight']],
        df_target[['entry_idx', 'split', 'mutation_key', 'complex_id', 'pdb_id', 'domain_weight']]
    ], axis=0).sort_values(by=['split', 'entry_idx']).reset_index(drop=True)
    
    out_csv = "results/stage84/STAGE84_DOMAIN_SHIFT.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved domain shift weights to {out_csv}")

if __name__ == '__main__':
    main()
