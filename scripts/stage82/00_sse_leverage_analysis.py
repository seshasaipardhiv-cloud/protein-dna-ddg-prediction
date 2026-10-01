"""
Stage 82 - Script 00: High-Leverage SSE Concentration Analysis
Analyzes squared-error leverage and cumulative concentration across development OOF predictions.
Ranks observations by SE_i = e_i^2 and computes the cumulative contributions of:
  - top 1%, 2%, 5%, 10%, 20% of mutations to total SSE, MAE, and RMSE
  - breakdown by complex, mutation type, structural archetype, and uncertainty.
Outputs:
  results/stage82/STAGE82_SSE_LEVERAGE.csv
"""
import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=== Stage 82 - Step 00: High-Leverage SSE Concentration Analysis ===")
    os.makedirs("results/stage82", exist_ok=True)
    
    # 1. Load Data
    df_oof = pd.read_csv("results/stage80/STAGE80_OOF_PREDICTIONS.csv")
    df_tail = pd.read_csv("results/stage80/STAGE80_EXTREME_EVENT_MODEL.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_unc = pd.read_csv("results/stage81/STAGE81_UNCERTAINTY_MODEL.csv")
    
    # Merge development subset (2,146 unique mutations)
    df_dev_tail = df_tail[df_tail['split'] == 'development'].reset_index(drop=True)
    df_dev_arch = df_arch[df_arch['split'] == 'development'].reset_index(drop=True)
    df_dev_unc = df_unc[df_unc['split'] == 'development'].reset_index(drop=True)
    
    base_map = dict(zip(df_dev_tail['mutation_key'], df_dev_tail['y_baseline']))
    arch_map = dict(zip(df_dev_arch['mutation_key'], df_dev_arch['archetype_name']))
    unc_map = dict(zip(df_dev_unc['mutation_key'], df_dev_unc['sigma_total']))
    u_idx_map = dict(zip(df_dev_unc['mutation_key'], df_dev_unc['uncertainty_index_u']))
    
    df = df_oof.copy()
    df['y_baseline_s76'] = df['mutation_key'].map(base_map).fillna(0.0)
    df['archetype_name'] = df['mutation_key'].map(arch_map).fillna("Unknown")
    df['sigma_total'] = df['mutation_key'].map(unc_map).fillna(1.0)
    df['uncertainty_index_u'] = df['mutation_key'].map(u_idx_map).fillna(0.5)
    
    # Calculate baseline errors: e_i = y_true - y_s76
    y_true = df['target_model_d_hierarchical'].values
    y_base = df['y_baseline_s76'].values
    e_base = y_true - y_base
    se_base = e_base ** 2
    abs_e_base = np.abs(e_base)
    
    df['residual_s76'] = e_base
    df['squared_error_s76'] = se_base
    df['abs_error_s76'] = abs_e_base
    
    total_muts = len(df)
    total_sse = float(np.sum(se_base))
    total_mae = float(np.mean(abs_e_base))
    total_rmse = float(np.sqrt(total_sse / total_muts))
    
    print(f"  Development Universe: N={total_muts} mutations.")
    print(f"  Stage 76 Baseline Total SSE:  {total_sse:.2f}")
    print(f"  Stage 76 Baseline Total MAE:  {total_mae:.4f}")
    print(f"  Stage 76 Baseline Total RMSE: {total_rmse:.4f}")
    
    # Rank by SE_i descending
    df_sorted = df.sort_values(by='squared_error_s76', ascending=False).reset_index(drop=True)
    
    # Cumulative concentration analysis
    cutoffs = [
        ("Top 1%", 0.01),
        ("Top 2%", 0.02),
        ("Top 5%", 0.05),
        ("Top 10%", 0.10),
        ("Top 20%", 0.20),
        ("Full Cohort", 1.00)
    ]
    
    leverage_records = []
    
    print("\n  " + "="*85)
    print("  HIGH-LEVERAGE SQUARED-ERROR CONCENTRATION (DEVELOPMENT UNIVERSE, N=2,146)")
    print("  " + "="*85)
    print(f"  {'Slice':12s} | {'Count':5s} | {'Slice SSE':10s} | {'% Total SSE':11s} | {'Slice MAE':9s} | {'% Total MAE':11s} | {'Min |e|':8s}")
    print("  " + "-"*85)
    
    for label, frac in cutoffs:
        k = max(1, int(np.ceil(frac * total_muts)))
        sub = df_sorted.iloc[:k]
        
        slice_sse = float(np.sum(sub['squared_error_s76']))
        slice_mae = float(np.mean(sub['abs_error_s76']))
        pct_sse = float(slice_sse / total_sse * 100.0)
        pct_mae = float(np.sum(sub['abs_error_s76']) / np.sum(df['abs_error_s76']) * 100.0)
        min_abs_e = float(sub['abs_error_s76'].min())
        
        # Subgroup dominance in this slice
        top_mtype = sub['mutation_type'].value_counts().index[0]
        top_arch = sub['archetype_name'].value_counts().index[0]
        mean_u = float(sub['uncertainty_index_u'].mean())
        
        print(f"  {label:12s} | {k:5d} | {slice_sse:10.2f} | {pct_sse:10.1f}% | {slice_mae:9.4f} | {pct_mae:10.1f}% | {min_abs_e:8.4f}")
        
        leverage_records.append({
            "slice_label": label,
            "mutation_count": k,
            "fraction_of_total": float(k / total_muts),
            "slice_sse": slice_sse,
            "pct_total_sse": pct_sse,
            "slice_mae": slice_mae,
            "pct_total_mae": pct_mae,
            "min_abs_error": min_abs_e,
            "dominant_mutation_type": top_mtype,
            "dominant_archetype": top_arch,
            "mean_uncertainty_u": mean_u
        })
        
    print("  " + "="*85 + "\n")
    
    df_lev = pd.DataFrame(leverage_records)
    out_csv = "results/stage82/STAGE82_SSE_LEVERAGE.csv"
    df_lev.to_csv(out_csv, index=False)
    print(f"  Saved High-Leverage SSE Concentration Table -> {out_csv}")

if __name__ == "__main__":
    main()
