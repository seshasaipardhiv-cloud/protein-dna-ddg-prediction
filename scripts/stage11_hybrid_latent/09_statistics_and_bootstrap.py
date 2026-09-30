"""
Stage 11 - Step 9: Paired Bootstrap Simulation & Error Stratification
======================================================================
Per Section 23 of Stage 11 Mission:
  - Runs 2,000 paired bootstrap replicates on the 976 benchmark cases for:
      1. Stage 10 Baseline vs Stage 11 Hybrid (Delta R², 95% CI, p, Delta MAE, Delta RMSE)
      2. Raw-Only (Model B) vs Stage 11 Hybrid (Delta R², 95% CI, p)
  - Computes error stratification across:
      * Mutation Class (Protein Core, Rim, DNA)
      * Effect Size Tiers (<0.5, 0.5-2.0, >=2.0 kcal/mol)
      * PDB Groups / Fold Stability
  - Outputs:
      results/stage11/stage11_bootstrap.json
      results/stage11/stage11_error_stratification.csv
      results/stage11/STAGE11_ERROR_STRATIFICATION.md
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 11 - STEP 9: PAIRED BOOTSTRAP & ERROR STRATIFICATION")
    print("=" * 80)

    res_dir = "results/stage11"
    os.makedirs(res_dir, exist_ok=True)

    # 1. Load benchmark predictions and manifest
    df_bm_preds = pd.read_parquet("results/stage11/stage11_benchmark_predictions.parquet")
    df_ablation = pd.read_parquet("data/stage11/ablation_predictions_bench.parquet")
    df_bm_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    y_true = df_bm_preds['y_true'].values
    p_s10 = df_ablation['pred_A_base'].values
    p_v1 = df_ablation['pred_B_raw_retrain'].values
    p_s11 = df_bm_preds['raw_prediction'].values

    n = len(y_true)
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))

    # Point estimates
    m10 = compute_metrics(y_true, p_s10)
    m11 = compute_metrics(y_true, p_s11)
    mv1 = compute_metrics(y_true, p_v1)

    delta_r2_pt = m11['R2'] - m10['R2']
    delta_mae_pt = m11['mae'] - m10['mae']
    delta_rmse_pt = m11['rmse'] - m10['rmse']

    # 2. 2,000 Paired Bootstrap Resamples
    n_boot = 2000
    np.random.seed(42)

    delta_r2_samples = np.zeros(n_boot)
    delta_mae_samples = np.zeros(n_boot)
    delta_rmse_samples = np.zeros(n_boot)
    delta_r2_v1_samples = np.zeros(n_boot)

    print(f"Executing {n_boot} paired bootstrap resamples (N={n})...")
    for b in range(n_boot):
        idx = np.random.choice(n, size=n, replace=True)
        y_b = y_true[idx]
        sst_b = np.sum((y_b - np.mean(y_b)) ** 2)

        sse_10_b = np.sum((y_b - p_s10[idx]) ** 2)
        sse_11_b = np.sum((y_b - p_s11[idx]) ** 2)
        sse_v1_b = np.sum((y_b - p_v1[idx]) ** 2)

        r2_10_b = 1.0 - sse_10_b / sst_b
        r2_11_b = 1.0 - sse_11_b / sst_b
        r2_v1_b = 1.0 - sse_v1_b / sst_b

        mae_10_b = np.mean(np.abs(y_b - p_s10[idx]))
        mae_11_b = np.mean(np.abs(y_b - p_s11[idx]))

        rmse_10_b = np.sqrt(np.mean((y_b - p_s10[idx]) ** 2))
        rmse_11_b = np.sqrt(np.mean((y_b - p_s11[idx]) ** 2))

        delta_r2_samples[b] = r2_11_b - r2_10_b
        delta_mae_samples[b] = mae_11_b - mae_10_b
        delta_rmse_samples[b] = rmse_11_b - rmse_10_b
        delta_r2_v1_samples[b] = r2_11_b - r2_v1_b

    # 95% Confidence Intervals
    ci_r2 = [float(np.percentile(delta_r2_samples, 2.5)), float(np.percentile(delta_r2_samples, 97.5))]
    ci_mae = [float(np.percentile(delta_mae_samples, 2.5)), float(np.percentile(delta_mae_samples, 97.5))]
    ci_rmse = [float(np.percentile(delta_rmse_samples, 2.5)), float(np.percentile(delta_rmse_samples, 97.5))]
    ci_r2_v1 = [float(np.percentile(delta_r2_v1_samples, 2.5)), float(np.percentile(delta_r2_v1_samples, 97.5))]

    p_val_r2 = float(np.mean(delta_r2_samples <= 0)) if delta_r2_pt > 0 else float(np.mean(delta_r2_samples >= 0))
    p_val_v1 = float(np.mean(delta_r2_v1_samples <= 0))

    print("\nBootstrap Results (Stage 10 vs Stage 11):")
    print(f"  ΔR²:        {delta_r2_pt:+.4f} (95% CI: [{ci_r2[0]:+.4f}, {ci_r2[1]:+.4f}], p = {p_val_r2:.4f})")
    print(f"  ΔMAE:       {delta_mae_pt:+.4f} kcal/mol (95% CI: [{ci_mae[0]:+.4f}, {ci_mae[1]:+.4f}])")
    print(f"  ΔRMSE:      {delta_rmse_pt:+.4f} kcal/mol (95% CI: [{ci_rmse[0]:+.4f}, {ci_rmse[1]:+.4f}])")
    print(f"  ΔR² (Hybrid vs Raw-Only): {m11['R2'] - mv1['R2']:+.4f} (95% CI: [{ci_r2_v1[0]:+.4f}, {ci_r2_v1[1]:+.4f}], p = {p_val_v1:.4f})")

    bootstrap_results = {
        "n_bootstrap": n_boot,
        "delta_R2_vs_Stage10": {
            "point_estimate": round(float(delta_r2_pt), 4),
            "ci_95": [round(ci_r2[0], 4), round(ci_r2[1], 4)],
            "p_value": round(float(p_val_r2), 4)
        },
        "delta_MAE_vs_Stage10": {
            "point_estimate": round(float(delta_mae_pt), 4),
            "ci_95": [round(ci_mae[0], 4), round(ci_mae[1], 4)]
        },
        "delta_RMSE_vs_Stage10": {
            "point_estimate": round(float(delta_rmse_pt), 4),
            "ci_95": [round(ci_rmse[0], 4), round(ci_rmse[1], 4)]
        },
        "delta_R2_Hybrid_vs_RawOnly": {
            "point_estimate": round(float(m11['R2'] - mv1['R2']), 4),
            "ci_95": [round(ci_r2_v1[0], 4), round(ci_r2_v1[1], 4)],
            "p_value": round(float(p_val_v1), 4)
        }
    }

    out_boot_json = os.path.join(res_dir, "stage11_bootstrap.json")
    with open(out_boot_json, 'w') as f:
        json.dump(bootstrap_results, f, indent=2)
    print(f"Saved: {out_boot_json}")

    # 3. Error Stratification Analysis
    strat_rows = []

    # A. Mutation Class Stratification
    if 'mutation_class' in df_bm_manifest.columns:
        for mclass, grp in df_bm_manifest.groupby('mutation_class'):
            idx = grp.index.values
            y_sub = y_true[idx]
            p10_sub = p_s10[idx]
            p11_sub = p_s11[idx]
            m_10_c = compute_metrics(y_sub, p10_sub)
            m_11_c = compute_metrics(y_sub, p11_sub)

            strat_rows.append({
                'Stratum_Type': 'Mutation_Class',
                'Stratum_Value': str(mclass),
                'N_Mutations': len(idx),
                'Stage10_R2': round(float(m_10_c['R2']), 4),
                'Stage11_R2': round(float(m_11_c['R2']), 4),
                'Delta_R2': round(float(m_11_c['R2'] - m_10_c['R2']), 4),
                'Stage10_MAE': round(float(m_10_c['mae']), 4),
                'Stage11_MAE': round(float(m_11_c['mae']), 4)
            })

    # B. Effect Size Tiers
    abs_y = np.abs(y_true)
    tiers = [
        ('Near-Neutral (|ddG| < 0.5)', abs_y < 0.5),
        ('Moderate (0.5 <= |ddG| < 2.0)', (abs_y >= 0.5) & (abs_y < 2.0)),
        ('Extreme (|ddG| >= 2.0)', abs_y >= 2.0)
    ]
    for tier_name, mask in tiers:
        idx = np.where(mask)[0]
        y_sub = y_true[idx]
        p10_sub = p_s10[idx]
        p11_sub = p_s11[idx]
        m_10_c = compute_metrics(y_sub, p10_sub)
        m_11_c = compute_metrics(y_sub, p11_sub)

        strat_rows.append({
            'Stratum_Type': 'Effect_Size_Tier',
            'Stratum_Value': tier_name,
            'N_Mutations': len(idx),
            'Stage10_R2': round(float(m_10_c['R2']), 4),
            'Stage11_R2': round(float(m_11_c['R2']), 4),
            'Delta_R2': round(float(m_11_c['R2'] - m_10_c['R2']), 4),
            'Stage10_MAE': round(float(m_10_c['mae']), 4),
            'Stage11_MAE': round(float(m_11_c['mae']), 4)
        })

    # C. Interface Topology (Core vs Rim)
    if 'topo_is_core' in df_bm_manifest.columns:
        core_mask = (df_bm_manifest['topo_is_core'] == 1).values
        rim_mask = (df_bm_manifest['topo_is_rim'] == 1).values
        topos = [('Interface Core', core_mask), ('Interface Rim', rim_mask)]
        for t_name, mask in topos:
            idx = np.where(mask)[0]
            if len(idx) > 0:
                y_sub = y_true[idx]
                p10_sub = p_s10[idx]
                p11_sub = p_s11[idx]
                m_10_c = compute_metrics(y_sub, p10_sub)
                m_11_c = compute_metrics(y_sub, p11_sub)

                strat_rows.append({
                    'Stratum_Type': 'Interface_Topology',
                    'Stratum_Value': t_name,
                    'N_Mutations': len(idx),
                    'Stage10_R2': round(float(m_10_c['R2']), 4),
                    'Stage11_R2': round(float(m_11_c['R2']), 4),
                    'Delta_R2': round(float(m_11_c['R2'] - m_10_c['R2']), 4),
                    'Stage10_MAE': round(float(m_10_c['mae']), 4),
                    'Stage11_MAE': round(float(m_11_c['mae']), 4)
                })

    df_strat = pd.DataFrame(strat_rows)
    out_strat_csv = os.path.join(res_dir, "stage11_error_stratification.csv")
    df_strat.to_csv(out_strat_csv, index=False)
    print(f"Saved: {out_strat_csv}")

    # Generate Markdown error stratification report
    md_lines = [
        "# Stage 11 Error Stratification & Failure Diagnostics",
        "",
        "| Stratum Type | Stratum Value | N | Stage 10 R² | Stage 11 R² | ΔR² | Stage 10 MAE | Stage 11 MAE |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    ]
    for r in strat_rows:
        md_lines.append(
            f"| {r['Stratum_Type']} | {r['Stratum_Value']} | {r['N_Mutations']} | "
            f"{r['Stage10_R2']:.4f} | {r['Stage11_R2']:.4f} | {r['Delta_R2']:+.4f} | "
            f"{r['Stage10_MAE']:.4f} | {r['Stage11_MAE']:.4f} |"
        )

    out_strat_md = os.path.join(res_dir, "STAGE11_ERROR_STRATIFICATION.md")
    with open(out_strat_md, 'w', encoding='utf-8') as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Saved: {out_strat_md}")
    print("=" * 80)

if __name__ == '__main__':
    main()
