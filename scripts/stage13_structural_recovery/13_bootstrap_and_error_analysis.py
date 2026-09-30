"""
Stage 13 - Step 13: Paired Bootstrap & Stratified Error Analysis
================================================================
Per Stage 13 Mission:
  - 2,000 paired bootstrap replicates comparing Stage 10 vs Stage 13 on benchmark (N=976):
      * ΔR², 95% CI, empirical p-value
      * ΔSSE, ΔMAE, ΔRMSE, fraction improved, fraction worsened
  - Produces:
      results/stage13/stage13_bootstrap.json
      results/stage13/top50_improved_cases.csv
      results/stage13/top50_worsened_cases.csv
      results/stage13/top50_sse_reduction_cases.csv
      results/stage13/top50_sse_increase_cases.csv
      results/stage13/stage13_error_stratification.csv
      results/stage13/stage13_error_analysis.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 13 - STEP 13: PAIRED BOOTSTRAP & ERROR ANALYSIS")
    print("=" * 80)

    # ── 1. Load predictions ───────────────────────────────────────────────────
    bm_pred_path = "results/stage13/stage13_benchmark_predictions.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    qc_path = "results/stage13/reconstruction_qc.parquet"

    assert os.path.exists(bm_pred_path) and os.path.exists(bm_manifest_path) and os.path.exists(qc_path)

    df_bm = pd.read_parquet(bm_pred_path)
    df_man = pd.read_parquet(bm_manifest_path).set_index('mutation_id')
    df_qc = pd.read_parquet(qc_path).set_index('mutation_id')

    y_true = df_bm['y_true'].values
    y_s10 = df_bm['stage10_pred'].values
    y_s13 = df_bm['stage13_final_pred'].values
    n = len(y_true)
    assert n == 976, f"Expected 976 cases, got {n}"

    # ── 2. Run 2,000 Paired Bootstrap Replicates ──────────────────────────────
    print("Running 2,000 paired bootstrap replicates (Stage 10 vs Stage 13)...")
    n_reps = 2000
    np.random.seed(42)

    delta_r2_list = []
    delta_sse_list = []
    delta_mae_list = []
    delta_rmse_list = []

    for b in range(n_reps):
        idx = np.random.choice(n, size=n, replace=True)
        y_b = y_true[idx]
        s10_b = y_s10[idx]
        s13_b = y_s13[idx]

        sst_b = np.sum((y_b - np.mean(y_b)) ** 2)
        if sst_b < 1e-4:
            continue

        sse_s10_b = np.sum((y_b - s10_b) ** 2)
        sse_s13_b = np.sum((y_b - s13_b) ** 2)

        r2_s10_b = 1.0 - (sse_s10_b / sst_b)
        r2_s13_b = 1.0 - (sse_s13_b / sst_b)

        mae_s10_b = np.mean(np.abs(y_b - s10_b))
        mae_s13_b = np.mean(np.abs(y_b - s13_b))

        rmse_s10_b = np.sqrt(np.mean((y_b - s10_b) ** 2))
        rmse_s13_b = np.sqrt(np.mean((y_b - s13_b) ** 2))

        delta_r2_list.append(r2_s13_b - r2_s10_b)
        delta_sse_list.append(sse_s13_b - sse_s10_b)
        delta_mae_list.append(mae_s13_b - mae_s10_b)
        delta_rmse_list.append(rmse_s13_b - rmse_s10_b)

    delta_r2_arr = np.array(delta_r2_list)
    ci_lower = float(np.percentile(delta_r2_arr, 2.5))
    ci_upper = float(np.percentile(delta_r2_arr, 97.5))
    p_value = float(np.mean(delta_r2_arr <= 0.0))

    # Per-sample improvements
    se_s10 = (y_true - y_s10) ** 2
    se_s13 = (y_true - y_s13) ** 2
    frac_improved = float(np.mean(se_s13 < se_s10))
    frac_worsened = float(np.mean(se_s13 > se_s10))

    mean_delta_r2 = float(np.mean(delta_r2_arr))
    mean_delta_sse = float(np.mean(delta_sse_list))
    mean_delta_mae = float(np.mean(delta_mae_list))
    mean_delta_rmse = float(np.mean(delta_rmse_list))

    print(f"\nBootstrap Results (N={n_reps}):")
    print(f"  ΔR²:               {mean_delta_r2:+.4f}")
    print(f"  95% CI:            [{ci_lower:+.4f}, {ci_upper:+.4f}]")
    print(f"  Empirical p-value: {p_value:.4f}")
    print(f"  ΔSSE:              {mean_delta_sse:+.2f}")
    print(f"  ΔMAE:              {mean_delta_mae:+.4f}")
    print(f"  ΔRMSE:             {mean_delta_rmse:+.4f}")
    print(f"  Fraction Improved: {frac_improved * 100:.1f}%")
    print(f"  Fraction Worsened: {frac_worsened * 100:.1f}%")

    bootstrap_data = {
        "n_replicates": n_reps,
        "delta_r2": round(mean_delta_r2, 4),
        "ci_95": [round(ci_lower, 4), round(ci_upper, 4)],
        "p_value": round(p_value, 4),
        "delta_sse": round(mean_delta_sse, 4),
        "delta_mae": round(mean_delta_mae, 4),
        "delta_rmse": round(mean_delta_rmse, 4),
        "fraction_improved": round(frac_improved, 4),
        "fraction_worsened": round(frac_worsened, 4),
    }

    out_boot = "results/stage13/stage13_bootstrap.json"
    with open(out_boot, 'w') as f:
        json.dump(bootstrap_data, f, indent=2)

    # ── 3. Top 50 Improved / Worsened Cases ───────────────────────────────────
    df_diff = df_bm.copy()
    df_diff['se_s10'] = se_s10
    df_diff['se_s13'] = se_s13
    df_diff['sse_reduction'] = se_s10 - se_s13  # Positive = improved
    df_diff['abs_err_s10'] = np.abs(y_true - y_s10)
    df_diff['abs_err_s13'] = np.abs(y_true - y_s13)
    df_diff['mae_reduction'] = df_diff['abs_err_s10'] - df_diff['abs_err_s13']

    # Attach metadata
    df_diff['pdb_id'] = [df_man.loc[m]['pdb_id'] if m in df_man.index else 'UNKNOWN' for m in df_diff['mutation_id']]
    df_diff['structure_quality'] = [df_qc.loc[m]['structure_quality'] if m in df_qc.index else 'UNKNOWN' for m in df_diff['mutation_id']]
    df_diff['reconstruction_confidence'] = [df_qc.loc[m]['reconstruction_confidence'] if m in df_qc.index else 0.5 for m in df_diff['mutation_id']]

    top50_improved = df_diff.sort_values(by='mae_reduction', ascending=False).head(50)
    top50_worsened = df_diff.sort_values(by='mae_reduction', ascending=True).head(50)
    top50_sse_red = df_diff.sort_values(by='sse_reduction', ascending=False).head(50)
    top50_sse_inc = df_diff.sort_values(by='sse_reduction', ascending=True).head(50)

    top50_improved.to_csv("results/stage13/top50_improved_cases.csv", index=False)
    top50_worsened.to_csv("results/stage13/top50_worsened_cases.csv", index=False)
    top50_sse_red.to_csv("results/stage13/top50_sse_reduction_cases.csv", index=False)
    top50_sse_inc.to_csv("results/stage13/top50_sse_increase_cases.csv", index=False)

    # ── 4. Stratification Analysis ────────────────────────────────────────────
    print("\nRunning Stratified Error Analysis...")
    strat_records = []

    # Strata definitions:
    # 1. Interface vs non-interface
    dist_if = np.array([float(df_man.loc[m].get('topo_dist_to_interface_A', 3.5)) if m in df_man.index else 3.5 for m in df_diff['mutation_id']])
    df_diff['is_interface'] = dist_if < 5.0

    # 2. Magnitude tier
    y_abs = np.abs(y_true)
    tier = np.where(y_abs < 0.5, 'near_neutral', np.where(y_abs < 1.5, 'moderate', 'extreme'))
    df_diff['magnitude_tier'] = tier

    groups_strat = [
        ('all_cases', np.ones(n, dtype=bool)),
        ('interface_cases', df_diff['is_interface'].values),
        ('non_interface_cases', ~df_diff['is_interface'].values),
        ('near_neutral_cases', df_diff['magnitude_tier'] == 'near_neutral'),
        ('moderate_cases', df_diff['magnitude_tier'] == 'moderate'),
        ('extreme_cases', df_diff['magnitude_tier'] == 'extreme'),
        ('high_structural_quality', df_diff['structure_quality'] == 'HIGH'),
        ('medium_structural_quality', df_diff['structure_quality'] == 'MEDIUM'),
    ]

    for sname, mask in groups_strat:
        n_s = int(mask.sum())
        if n_s == 0: continue
        sub_yt = y_true[mask]
        sub_s10 = y_s10[mask]
        sub_s13 = y_s13[mask]

        sst_s = np.sum((sub_yt - np.mean(sub_yt)) ** 2)
        sse_s10_s = np.sum((sub_yt - sub_s10) ** 2)
        sse_s13_s = np.sum((sub_yt - sub_s13) ** 2)
        r2_s10_s = 1.0 - (sse_s10_s / sst_s) if sst_s > 0 else 0.0
        r2_s13_s = 1.0 - (sse_s13_s / sst_s) if sst_s > 0 else 0.0
        mae_s10_s = np.mean(np.abs(sub_yt - sub_s10))
        mae_s13_s = np.mean(np.abs(sub_yt - sub_s13))

        strat_records.append({
            'stratum': sname,
            'n_cases': n_s,
            's10_r2': round(float(r2_s10_s), 4),
            's13_r2': round(float(r2_s13_s), 4),
            'delta_r2': round(float(r2_s13_s - r2_s10_s), 4),
            's10_mae': round(float(mae_s10_s), 4),
            's13_mae': round(float(mae_s13_s), 4),
            'delta_mae': round(float(mae_s13_s - mae_s10_s), 4),
            's10_sse': round(float(sse_s10_s), 2),
            's13_sse': round(float(sse_s13_s), 2),
            'delta_sse': round(float(sse_s13_s - sse_s10_s), 2),
        })

    df_strat = pd.DataFrame(strat_records)
    out_strat = "results/stage13/stage13_error_stratification.csv"
    out_err = "results/stage13/stage13_error_analysis.csv"
    df_strat.to_csv(out_strat, index=False)
    df_diff.to_csv(out_err, index=False)

    print(df_strat.to_string(index=False))
    print(f"\nSaved Error Analysis files:")
    print(f"  {out_boot}")
    print(f"  {out_strat}")
    print(f"  {out_err}")
    print("=" * 80)
    print("STAGE 13 - STEP 13 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
