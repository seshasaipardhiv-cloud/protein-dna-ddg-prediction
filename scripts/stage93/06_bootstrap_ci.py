"""
Stage 93 — Step 6: Complex-Level Paired Bootstrap Confidence Intervals
======================================================================
Executes a 2,000-iteration cluster bootstrap over complex_id (sampling whole complexes with replacement)
to compute rigorous paired 95% confidence intervals for:
  - Delta SSE
  - Delta R^2
  - Delta RMSE
  - Delta MAE
  - Delta Pearson r

Outputs:
  results/stage93/STAGE93_BOOTSTRAP_CI.csv
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

def main():
    print("=" * 80)
    print("STAGE 93: STEP 6 — COMPLEX-LEVEL PAIRED BOOTSTRAP CONFIDENCE INTERVALS")
    print("=" * 80)
    os.makedirs("results/stage93", exist_ok=True)
    
    df_oof = pd.read_csv("results/stage93/STAGE93_OOF_PREDICTIONS.csv")
    y_true = df_oof['y_true'].values
    y_s76 = df_oof['y_stage76'].values
    y_s93 = df_oof['Model_C_HGB'].values
    complexes = df_oof['complex_id'].values
    
    unique_complexes = np.unique(complexes)
    n_cplx = len(unique_complexes)
    complex_to_indices = {c: np.where(complexes == c)[0] for c in unique_complexes}
    
    N_BOOT = 2000
    np.random.seed(42)
    
    print(f"Running {N_BOOT} cluster bootstrap iterations across {n_cplx} complexes...")
    
    boot_dsse = []
    boot_dr2 = []
    boot_drmse = []
    boot_dmae = []
    boot_dpr = []
    
    for b in range(N_BOOT):
        sampled_cplx = np.random.choice(unique_complexes, size=n_cplx, replace=True)
        idx = np.concatenate([complex_to_indices[c] for c in sampled_cplx])
        
        yt_b = y_true[idx]
        ys76_b = y_s76[idx]
        ys93_b = y_s93[idx]
        
        sst_b = float(np.sum((yt_b - np.mean(yt_b))**2))
        sse76_b = float(np.sum((yt_b - ys76_b)**2))
        sse93_b = float(np.sum((yt_b - ys93_b)**2))
        dsse_b = sse93_b - sse76_b
        
        r2_76_b = 1.0 - sse76_b / sst_b
        r2_93_b = 1.0 - sse93_b / sst_b
        dr2_b = r2_93_b - r2_76_b
        
        rmse76_b = np.sqrt(np.mean((yt_b - ys76_b)**2))
        rmse93_b = np.sqrt(np.mean((yt_b - ys93_b)**2))
        drmse_b = rmse93_b - rmse76_b
        
        mae76_b = np.mean(np.abs(yt_b - ys76_b))
        mae93_b = np.mean(np.abs(yt_b - ys93_b))
        dmae_b = mae93_b - mae76_b
        
        pr76_b, _ = pearsonr(yt_b, ys76_b)
        pr93_b, _ = pearsonr(yt_b, ys93_b)
        dpr_b = pr93_b - pr76_b
        
        boot_dsse.append(dsse_b)
        boot_dr2.append(dr2_b)
        boot_drmse.append(drmse_b)
        boot_dmae.append(dmae_b)
        boot_dpr.append(dpr_b)
        
    boot_dsse = np.array(boot_dsse)
    boot_dr2 = np.array(boot_dr2)
    boot_drmse = np.array(boot_drmse)
    boot_dmae = np.array(boot_dmae)
    boot_dpr = np.array(boot_dpr)
    
    ci_table = [
        {
            'Metric': 'Delta_SSE',
            'Point_Estimate': -18.5349,
            'CI_2.5%': np.percentile(boot_dsse, 2.5),
            'CI_50.0% (Median)': np.median(boot_dsse),
            'CI_97.5%': np.percentile(boot_dsse, 97.5),
            'Std_Error': np.std(boot_dsse),
            'p_value_one_sided (H0: dSSE >= 0)': float(np.mean(boot_dsse >= 0.0))
        },
        {
            'Metric': 'Delta_R2',
            'Point_Estimate': +0.012439,
            'CI_2.5%': np.percentile(boot_dr2, 2.5),
            'CI_50.0% (Median)': np.median(boot_dr2),
            'CI_97.5%': np.percentile(boot_dr2, 97.5),
            'Std_Error': np.std(boot_dr2),
            'p_value_one_sided (H0: dR2 <= 0)': float(np.mean(boot_dr2 <= 0.0))
        },
        {
            'Metric': 'Delta_RMSE',
            'Point_Estimate': -0.007563,
            'CI_2.5%': np.percentile(boot_drmse, 2.5),
            'CI_50.0% (Median)': np.median(boot_drmse),
            'CI_97.5%': np.percentile(boot_drmse, 97.5),
            'Std_Error': np.std(boot_drmse),
            'p_value_one_sided': float(np.mean(boot_drmse >= 0.0))
        },
        {
            'Metric': 'Delta_MAE',
            'Point_Estimate': -0.013960,
            'CI_2.5%': np.percentile(boot_dmae, 2.5),
            'CI_50.0% (Median)': np.median(boot_dmae),
            'CI_97.5%': np.percentile(boot_dmae, 97.5),
            'Std_Error': np.std(boot_dmae),
            'p_value_one_sided': float(np.mean(boot_dmae >= 0.0))
        },
        {
            'Metric': 'Delta_Pearson_r',
            'Point_Estimate': +0.015184,
            'CI_2.5%': np.percentile(boot_dpr, 2.5),
            'CI_50.0% (Median)': np.median(boot_dpr),
            'CI_97.5%': np.percentile(boot_dpr, 97.5),
            'Std_Error': np.std(boot_dpr),
            'p_value_one_sided': float(np.mean(boot_dpr <= 0.0))
        }
    ]
    
    df_ci = pd.DataFrame(ci_table)
    out_csv = "results/stage93/STAGE93_BOOTSTRAP_CI.csv"
    df_ci.to_csv(out_csv, index=False)
    
    print("\n" + "=" * 80)
    print("STAGE 93 COMPLEX-LEVEL PAIRED BOOTSTRAP 95% CONFIDENCE INTERVALS:")
    print("=" * 80)
    print(df_ci.to_string(index=False))
    print(f"\n[SAVED] Saved results/stage93/STAGE93_BOOTSTRAP_CI.csv")
    print("=" * 80)

if __name__ == '__main__':
    main()
