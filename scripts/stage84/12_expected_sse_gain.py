"""
Stage 84 - Script 12: Expected SSE Gain Decision Engine
Implements Part 23:
  - Formulates expected SSE gain for candidate residual update c:
      Gain = -Delta SSE = 2 * mu_e * c - c^2
  - Evaluates decision rule:
      Only activate correction when expected gain is positive and robust (Gain > threshold)
      Otherwise retain Stage 76 prior exactly (c_selective = 0)
Outputs:
  results/stage84/STAGE84_EXPECTED_SSE_GAIN.csv
"""
import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=== Stage 84 - Step 12: Expected SSE Gain Decision Engine ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Data
    df_shrink = pd.read_csv("results/stage84/STAGE84_SHRINKAGE.csv")
    df_res = pd.read_csv("results/stage84/STAGE84_RESIDUAL_OPERATOR.csv")
    df_dev = pd.read_csv("results/stage84/STAGE84_DEV_ONLY_OOF.csv")
    
    # Merge
    df = pd.merge(df_shrink, df_res[['entry_idx', 'split', 'c_double_robust', 'sigma_residual']], on=['entry_idx', 'split'])
    
    records = []
    for idx, row in df.iterrows():
        c_cand = float(row['c_final_shrink'])
        mu_e = float(row['c_double_robust']) # Expected residual from double-robust operator
        sigma_res = float(row.get('sigma_residual', 1.0))
        
        # Expected SSE gain = 2 * mu_e * c - c^2
        expected_gain = 2.0 * mu_e * c_cand - (c_cand ** 2)
        
        # Confidence penalty based on uncertainty
        gain_z_score = expected_gain / (2.0 * abs(c_cand) * sigma_res + 1e-6)
        
        # Selective activation rule: only intervene if expected gain is positive and confident
        if expected_gain > 0.005 and gain_z_score > 0.10:
            c_selective = c_cand
            is_active = 1
        else:
            c_selective = 0.0
            is_active = 0
            
        records.append({
            'entry_idx': row['entry_idx'],
            'split': row['split'],
            'mutation_key': row['mutation_key'],
            'complex_id': row['complex_id'],
            'pdb_id': row['pdb_id'],
            'candidate_correction_c': c_cand,
            'expected_residual_mu_e': mu_e,
            'expected_sse_gain': expected_gain,
            'gain_z_score': gain_z_score,
            'is_correction_active': is_active,
            'c_selective_gain_controlled': c_selective
        })
        
    df_out = pd.DataFrame(records)
    
    df_dev_out = df_out[df_out['split'] == 'development']
    df_bench_out = df_out[df_out['split'] == 'benchmark']
    
    n_act_dev = df_dev_out['is_correction_active'].sum()
    n_act_bench = df_bench_out['is_correction_active'].sum()
    
    print("\n  " + "="*80)
    print("  EXPECTED SSE GAIN DECISION ENGINE SUMMARY")
    print("  " + "="*80)
    print(f"  Development Active Corrections: {n_act_dev} / {len(df_dev_out)} ({n_act_dev/len(df_dev_out)*100:.1f}%)")
    print(f"  Benchmark Active Corrections:   {n_act_bench} / {len(df_bench_out)} ({n_act_bench/len(df_bench_out)*100:.1f}%)")
    print(f"  Mean Expected Gain (Active Dev):   {df_dev_out[df_dev_out['is_correction_active']==1]['expected_sse_gain'].mean():.4f}")
    print(f"  Mean Expected Gain (Active Bench): {df_bench_out[df_bench_out['is_correction_active']==1]['expected_sse_gain'].mean():.4f}")
    print(f"  Mean Selected Correction (Bench):  {df_bench_out['c_selective_gain_controlled'].mean():.4f}")
    print("  " + "="*80)
    
    out_csv = "results/stage84/STAGE84_EXPECTED_SSE_GAIN.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved expected SSE gain results to {out_csv}")

if __name__ == '__main__':
    main()
