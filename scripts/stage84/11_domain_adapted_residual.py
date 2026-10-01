"""
Stage 84 - Script 11: Bayesian Shrinkage Regularization for Residual Operator
Implements Part 22:
  - Formulates empirical-Bayes shrinkage prior:
      c ~ N(0, tau^2(X))
  - tau(X) increases when physical evidence is strong (high operator agreement, low novelty)
  - tau(X) decreases under domain shift or predictive uncertainty:
      w_shrink(X) = tau^2(X) / (tau^2(X) + sigma_e^2(X))
      c_final = c_multiscale_raw * w_shrink(X)
  - Continuous Bayesian shrinkage replaces hard fixed-bound clipping
Outputs:
  results/stage84/STAGE84_SHRINKAGE.csv
"""
import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=== Stage 84 - Step 11: Bayesian Shrinkage Regularization ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Data
    df_ctx = pd.read_csv("results/stage84/STAGE84_COMPLEX_CONTEXT.csv")
    df_res = pd.read_csv("results/stage84/STAGE84_RESIDUAL_OPERATOR.csv")
    df_nov = pd.read_csv("results/stage83/STAGE83_NOVELTY_MODEL.csv")
    df_domain = pd.read_csv("results/stage84/STAGE84_DOMAIN_SHIFT.csv")
    
    # Merge
    df = pd.merge(df_ctx, df_res[['entry_idx', 'split', 'c_operator_A', 'c_operator_B', 'sigma_residual']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_nov[['entry_idx', 'split', 'novelty_dampening_factor', 'structural_novelty_score']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_domain[['entry_idx', 'split', 'domain_weight']], on=['entry_idx', 'split'])
    
    records = []
    for idx, row in df.iterrows():
        c_raw = float(row['c_multiscale_raw'])
        c_A = float(row['c_operator_A'])
        c_B = float(row['c_operator_B'])
        sigma_res = float(row.get('sigma_residual', 1.0))
        damp_nov = float(row.get('novelty_dampening_factor', 0.8))
        dom_w = float(row.get('domain_weight', 1.0))
        
        # Evidence strength: agreement between statistical (A) and physical (B) operators
        operator_diff = abs(c_A - c_B)
        evidence_strength = 1.0 / (1.0 + operator_diff * 1.2)
        
        # Domain transferability factor
        transferability = damp_nov * min(1.5, dom_w)
        
        # Prior variance tau^2(X): increases when evidence and transferability are high
        # Base prior variance: tau_0^2 ~ 0.04 (corresponds to prior std ~ 0.2 kcal/mol)
        tau_sq = 0.04 * (evidence_strength ** 2) * (transferability ** 2)
        
        # Bayesian shrinkage factor: tau^2 / (tau^2 + sigma^2)
        w_shrink = float(tau_sq / (tau_sq + (sigma_res ** 2) * 0.25))
        
        # Final continuous-shrinkage correction
        c_final = float(c_raw * w_shrink)
        
        records.append({
            'entry_idx': row['entry_idx'],
            'split': row['split'],
            'mutation_key': row['mutation_key'],
            'complex_id': row['complex_id'],
            'pdb_id': row['pdb_id'],
            'c_multiscale_raw': c_raw,
            'operator_agreement': evidence_strength,
            'domain_transferability': transferability,
            'tau_sq_prior': tau_sq,
            'bayesian_shrinkage_weight': w_shrink,
            'c_final_shrink': c_final
        })
        
    df_out = pd.DataFrame(records)
    
    df_dev = df_out[df_out['split'] == 'development']
    df_bench = df_out[df_out['split'] == 'benchmark']
    
    print("\n  " + "="*80)
    print("  BAYESIAN SHRINKAGE REGULARIZATION SUMMARY")
    print("  " + "="*80)
    print(f"  Development Shrinkage Weight (Mean / Std): {df_dev['bayesian_shrinkage_weight'].mean():.4f} / {df_dev['bayesian_shrinkage_weight'].std():.4f}")
    print(f"  Benchmark Shrinkage Weight (Mean / Std):   {df_bench['bayesian_shrinkage_weight'].mean():.4f} / {df_bench['bayesian_shrinkage_weight'].std():.4f}")
    print(f"  Development c_final (Mean / Std / Max):    {df_dev['c_final_shrink'].mean():.4f} / {df_dev['c_final_shrink'].std():.4f} / {df_dev['c_final_shrink'].max():.4f}")
    print(f"  Benchmark c_final (Mean / Std / Max):      {df_bench['c_final_shrink'].mean():.4f} / {df_bench['c_final_shrink'].std():.4f} / {df_bench['c_final_shrink'].max():.4f}")
    print("  " + "="*80)
    
    out_csv = "results/stage84/STAGE84_SHRINKAGE.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved Bayesian shrinkage features to {out_csv}")

if __name__ == '__main__':
    main()
