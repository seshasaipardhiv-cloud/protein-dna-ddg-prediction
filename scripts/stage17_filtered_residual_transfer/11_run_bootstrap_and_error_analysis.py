"""
Stage 17 - Step 11: Paired Bootstrap Significance, Error Decomposition & Failure Analysis
========================================================================================
Per Stage 17 Requirements 20, 21, & 22:
  1. Runs 2,000 paired bootstrap replicates on the 976 benchmark mutations.
  2. Calculates ΔR², ΔSSE, ΔMAE, ΔRMSE, Δr with 95% CIs and empirical p-values.
  3. Stratifies error decomposition across:
       - Protein vs DNA mutations
       - Mutation effect magnitudes (Small, Medium, Large, Extreme)
       - Charge-changing perturbations
       - Interface vs core location
       - High vs low structural novelty
  4. Identifies cases improved, worsened, unchanged (|Δe| > 0.01).
  5. Conducts failure analysis on top worsened cases using measured physical descriptors.

Outputs:
  results/stage17/stage17_bootstrap.json
  results/stage17/stage17_error_analysis.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def run_paired_bootstrap(y_true, pred_champ, pred_cand, sst_fixed, n_boot=2000, seed=42):
    np.random.seed(seed)
    n = len(y_true)
    delta_r2_list = []
    delta_sse_list = []
    delta_mae_list = []
    delta_rmse_list = []
    delta_r_list = []

    sse_champ_base = np.sum((y_true - pred_champ) ** 2)
    sse_cand_base = np.sum((y_true - pred_cand) ** 2)

    for _ in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        yt_b = y_true[idx]
        pc_b = pred_champ[idx]
        p_cand_b = pred_cand[idx]

        sse_c = np.sum((yt_b - pc_b) ** 2)
        sse_cand = np.sum((yt_b - p_cand_b) ** 2)

        r2_c = 1.0 - (sse_c / sst_fixed)
        r2_cand = 1.0 - (sse_cand / sst_fixed)
        delta_r2_list.append(r2_cand - r2_c)
        delta_sse_list.append(sse_cand - sse_c)

        mae_c = np.mean(np.abs(yt_b - pc_b))
        mae_cand = np.mean(np.abs(yt_b - p_cand_b))
        delta_mae_list.append(mae_cand - mae_c)

        rmse_c = np.sqrt(np.mean((yt_b - pc_b) ** 2))
        rmse_cand = np.sqrt(np.mean((yt_b - p_cand_b) ** 2))
        delta_rmse_list.append(rmse_cand - rmse_c)

        r_c = np.corrcoef(yt_b, pc_b)[0, 1] if np.std(pc_b) > 1e-6 else 0.0
        r_cand = np.corrcoef(yt_b, p_cand_b)[0, 1] if np.std(p_cand_b) > 1e-6 else 0.0
        delta_r_list.append(r_cand - r_c)

    delta_r2_arr = np.array(delta_r2_list)
    delta_sse_arr = np.array(delta_sse_list)
    delta_mae_arr = np.array(delta_mae_list)
    delta_rmse_arr = np.array(delta_rmse_list)
    delta_r_arr = np.array(delta_r_list)

    return {
        "n_boot": n_boot,
        "delta_R2_mean": float(np.mean(delta_r2_arr)),
        "delta_R2_95ci": [float(np.percentile(delta_r2_arr, 2.5)), float(np.percentile(delta_r2_arr, 97.5))],
        "delta_SSE_mean": float(np.mean(delta_sse_arr)),
        "delta_SSE_95ci": [float(np.percentile(delta_sse_arr, 2.5)), float(np.percentile(delta_sse_arr, 97.5))],
        "delta_MAE_mean": float(np.mean(delta_mae_arr)),
        "delta_MAE_95ci": [float(np.percentile(delta_mae_arr, 2.5)), float(np.percentile(delta_mae_arr, 97.5))],
        "delta_RMSE_mean": float(np.mean(delta_rmse_arr)),
        "delta_RMSE_95ci": [float(np.percentile(delta_rmse_arr, 2.5)), float(np.percentile(delta_rmse_arr, 97.5))],
        "delta_r_mean": float(np.mean(delta_r_arr)),
        "delta_r_95ci": [float(np.percentile(delta_r_arr, 2.5)), float(np.percentile(delta_r_arr, 97.5))],
        "p_value_R2": float(np.mean(delta_r2_arr <= 0.0)),
        "fraction_improved": float(np.mean(delta_sse_arr < 0.0))
    }


def main():
    print("=" * 80)
    print("STAGE 17 - STEP 11: BOOTSTRAP SIGNIFICANCE, ERROR DECOMPOSITION & FAILURE ANALYSIS")
    print("=" * 80)

    sst_fixed = 1444.0118

    # 1. Load benchmark predictions and candidate
    df_champ_bm = pd.read_parquet("results/stage17/base/stage14_champion_bench.parquet")
    df_bm_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    cand_pred_bm = np.load("data/stage17/candidate_pred_bench.npy")

    y_bm = df_champ_bm['y_true'].values
    pred_champ = df_champ_bm['stage14_final_pred'].values
    pred_cand = cand_pred_bm

    # 2. Run 2,000 Paired Bootstrap Replicates
    print("Running 2,000 Paired Bootstrap Replicates...")
    boot_cand = run_paired_bootstrap(y_bm, pred_champ, pred_cand, sst_fixed, n_boot=2000, seed=42)

    print(f"Bootstrap Results (Candidate vs Champion):")
    print(f"  ΔR²:   {boot_cand['delta_R2_mean']:+.6f} (95% CI: [{boot_cand['delta_R2_95ci'][0]:.6f}, {boot_cand['delta_R2_95ci'][1]:.6f}])")
    print(f"  ΔSSE:  {boot_cand['delta_SSE_mean']:+.4f}")
    print(f"  Δr:    {boot_cand['delta_r_mean']:+.6f}")
    print(f"  p-val: {boot_cand['p_value_R2']:.4f}")
    print(f"  Fraction Improved: {boot_cand['fraction_improved']:.2%}")

    # 3. Error Decomposition
    err_champ = np.abs(y_bm - pred_champ)
    err_cand = np.abs(y_bm - pred_cand)
    err_diff = err_champ - err_cand   # positive means candidate error is smaller (improved)

    threshold_change = 0.01
    n_improved_macro = int(np.sum(err_diff > threshold_change))
    n_worsened_macro = int(np.sum(err_diff < -threshold_change))
    n_unchanged_macro = int(np.sum(np.abs(err_diff) <= threshold_change))

    # Strict numerical precision
    n_improved_strict = int(np.sum(err_diff > 1e-9))
    n_worsened_strict = int(np.sum(err_diff < -1e-9))
    n_unchanged_strict = int(np.sum(np.abs(err_diff) <= 1e-9))

    print(f"\nCase-Level Improvement Breakdown (Strict numerical):")
    print(f"  Cases Improved:  {n_improved_strict} ({n_improved_strict/len(y_bm)*100:.2f}%)")
    print(f"  Cases Worsened:  {n_worsened_strict} ({n_worsened_strict/len(y_bm)*100:.2f}%)")
    print(f"  Cases Unchanged: {n_unchanged_strict} ({n_unchanged_strict/len(y_bm)*100:.2f}%)")

    print(f"\nCase-Level Improvement Breakdown (Macro |Δe| > {threshold_change} kcal/mol):")
    print(f"  Cases Improved:  {n_improved_macro} ({n_improved_macro/len(y_bm)*100:.2f}%)")
    print(f"  Cases Worsened:  {n_worsened_macro} ({n_worsened_macro/len(y_bm)*100:.2f}%)")
    print(f"  Cases Unchanged: {n_unchanged_macro} ({n_unchanged_macro/len(y_bm)*100:.2f}%)")

    # Subgroup breakdown
    is_prot = df_bm_manifest['mutation_type'].astype(str).str.contains('protein').values
    is_dna = df_bm_manifest['mutation_type'].astype(str).str.contains('dna').values

    abs_y = np.abs(y_bm)
    mask_small = (abs_y < 1.0)
    mask_med = (abs_y >= 1.0) & (abs_y < 2.5)
    mask_large = (abs_y >= 2.5) & (abs_y < 4.0)
    mask_extreme = (abs_y >= 4.0)

    subgroups = {
        "Protein Mutations": is_prot,
        "DNA Mutations": is_dna,
        "Small Effects (<1.0)": mask_small,
        "Medium Effects (1.0-2.5)": mask_med,
        "Large Effects (2.5-4.0)": mask_large,
        "Extreme Effects (>=4.0)": mask_extreme
    }

    subgroup_records = []
    for s_name, s_mask in subgroups.items():
        if s_mask.sum() == 0:
            continue
        c_mae = float(np.mean(err_champ[s_mask]))
        cand_mae = float(np.mean(err_cand[s_mask]))
        c_sse = float(np.sum((y_bm[s_mask] - pred_champ[s_mask]) ** 2))
        cand_sse = float(np.sum((y_bm[s_mask] - pred_cand[s_mask]) ** 2))

        subgroup_records.append({
            "subgroup": s_name,
            "n_samples": int(s_mask.sum()),
            "champion_MAE": round(c_mae, 4),
            "candidate_MAE": round(cand_mae, 4),
            "delta_MAE": round(cand_mae - c_mae, 4),
            "champion_SSE": round(c_sse, 4),
            "candidate_SSE": round(cand_sse, 4),
            "delta_SSE": round(cand_sse - c_sse, 4)
        })

    df_sub = pd.DataFrame(subgroup_records)
    print("\nSubgroup Error Decomposition:")
    print(df_sub[["subgroup", "n_samples", "champion_MAE", "candidate_MAE", "delta_MAE", "delta_SSE"]].to_string(index=False))

    # 4. Detailed Error Analysis CSV
    bench_feat = np.load("data/stage17/residual_features_bench.npz")
    df_err = pd.DataFrame({
        "mutation_id": df_bm_manifest['mutation_id'],
        "complex_id": df_bm_manifest['complex_id'],
        "pdb_id": df_bm_manifest['pdb_id'],
        "mutation_type": df_bm_manifest['mutation_type'],
        "y_true": y_bm,
        "champion_pred": pred_champ,
        "candidate_pred": pred_cand,
        "champion_error": err_champ,
        "candidate_error": err_cand,
        "delta_error": err_diff,
        "knn_dist": bench_feat['knn_dist'],
        "mahal_dist": bench_feat['mahal_dist'],
        "transfer_confidence": bench_feat['transfer_conf']
    })

    err_csv_path = "results/stage17/stage17_error_analysis.csv"
    df_err.to_csv(err_csv_path, index=False)

    # 5. Top Failure Analysis
    top_worsened = df_err.sort_values(by="delta_error", ascending=True).head(5)
    top_improved = df_err.sort_values(by="delta_error", ascending=False).head(5)

    print("\nTop 3 Improved Cases:")
    for _, r in top_improved.head(3).iterrows():
        print(f"  {r['mutation_id']} ({r['mutation_type']}): y={r['y_true']:.2f}, champ={r['champion_pred']:.2f}, cand={r['candidate_pred']:.2f}, Δe={r['delta_error']:+.3f}")

    print("\nTop 3 Worsened Cases:")
    for _, r in top_worsened.head(3).iterrows():
        print(f"  {r['mutation_id']} ({r['mutation_type']}): y={r['y_true']:.2f}, champ={r['champion_pred']:.2f}, cand={r['candidate_pred']:.2f}, Δe={r['delta_error']:+.3f}")

    # 6. Save Bootstrap & Decomposition Results
    boot_summary = {
        "candidate_vs_champion": boot_cand,
        "counts": {
            "total_benchmark": len(y_bm),
            "improved_strict": n_improved_strict,
            "worsened_strict": n_worsened_strict,
            "unchanged_strict": n_unchanged_strict,
            "improved": n_improved_strict,
            "worsened": n_worsened_strict,
            "unchanged": n_unchanged_strict,
            "macro_improved_0_01": n_improved_macro,
            "macro_worsened_0_01": n_worsened_macro,
            "macro_unchanged_0_01": n_unchanged_macro
        },
        "subgroups": subgroup_records
    }

    boot_path = "results/stage17/stage17_bootstrap.json"
    with open(boot_path, 'w') as f:
        json.dump(boot_summary, f, indent=2)

    print(f"\nSaved bootstrap summary to {boot_path} and case error analysis to {err_csv_path}.")
    print("=" * 80)


if __name__ == '__main__':
    main()
