"""
Stage 14 - Step 13: Paired Bootstrap & Stratified Error Analysis
================================================================
Per Stage 14 Section 25:
  - 2,000 paired bootstrap replicates comparing Stage 13 Champion vs Stage 14:
      * ΔR², 95% CI, empirical p-value
      * ΔSSE, ΔMAE, ΔRMSE, fraction improved, fraction worsened
  - Produces:
      results/stage14/stage14_bootstrap.json
      results/stage14/top50_improved.csv
      results/stage14/top50_worsened.csv
      results/stage14/top50_improved_cases.csv
      results/stage14/top50_worsened_cases.csv
      results/stage14/stage14_error_stratification.csv
      results/stage14/stage14_error_analysis.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 14 - STEP 13: PAIRED BOOTSTRAP & ERROR ANALYSIS")
    print("=" * 80)

    # ── 1. Load predictions & metadata ─────────────────────────────────────────
    bm_pred_path = "results/stage14/stage14_benchmark_predictions.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    unc_path = "results/stage14/energy_uncertainty.parquet"
    mech_path = "results/stage14/mechanism_and_ood_scores.parquet"

    assert os.path.exists(bm_pred_path) and os.path.exists(bm_manifest_path)
    assert os.path.exists(unc_path) and os.path.exists(mech_path)

    df_bm = pd.read_parquet(bm_pred_path)
    df_man = pd.read_parquet(bm_manifest_path).set_index('mutation_id')
    df_unc = pd.read_parquet(unc_path).set_index('mutation_id')
    df_mech = pd.read_parquet(mech_path).set_index('mutation_id')

    y_true = df_bm['y_true'].values.astype(np.float64)
    y_s13 = df_bm['stage13_pred'].values.astype(np.float64)
    y_s14 = df_bm['stage14_final_pred'].values.astype(np.float64)
    n = len(y_true)
    assert n == 976, f"Expected 976 cases, got {n}"

    # ── 2. Run 2,000 Paired Bootstrap Replicates ──────────────────────────────
    print("Running 2,000 paired bootstrap replicates (Stage 13 vs Stage 14)...")
    n_reps = 2000
    np.random.seed(42)

    delta_r2_list = []
    delta_sse_list = []
    delta_mae_list = []
    delta_rmse_list = []

    for b in range(n_reps):
        idx = np.random.choice(n, size=n, replace=True)
        y_b = y_true[idx]
        s13_b = y_s13[idx]
        s14_b = y_s14[idx]

        sst_b = np.sum((y_b - np.mean(y_b)) ** 2)
        if sst_b < 1e-4:
            continue

        sse_s13_b = np.sum((y_b - s13_b) ** 2)
        sse_s14_b = np.sum((y_b - s14_b) ** 2)

        r2_s13_b = 1.0 - (sse_s13_b / sst_b)
        r2_s14_b = 1.0 - (sse_s14_b / sst_b)

        mae_s13_b = np.mean(np.abs(y_b - s13_b))
        mae_s14_b = np.mean(np.abs(y_b - s14_b))

        rmse_s13_b = np.sqrt(np.mean((y_b - s13_b) ** 2))
        rmse_s14_b = np.sqrt(np.mean((y_b - s14_b) ** 2))

        delta_r2_list.append(r2_s14_b - r2_s13_b)
        delta_sse_list.append(sse_s14_b - sse_s13_b)
        delta_mae_list.append(mae_s14_b - mae_s13_b)
        delta_rmse_list.append(rmse_s14_b - rmse_s13_b)

    delta_r2_arr = np.array(delta_r2_list)
    ci_lower = float(np.percentile(delta_r2_arr, 2.5))
    ci_upper = float(np.percentile(delta_r2_arr, 97.5))
    p_value = float(np.mean(delta_r2_arr <= 0.0))

    # Per-sample improvements
    se_s13 = (y_true - y_s13) ** 2
    se_s14 = (y_true - y_s14) ** 2
    frac_improved = float(np.mean(se_s14 < se_s13))
    frac_worsened = float(np.mean(se_s14 > se_s13))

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

    out_boot = "results/stage14/stage14_bootstrap.json"
    with open(out_boot, 'w') as f:
        json.dump(bootstrap_data, f, indent=2)

    # ── 3. Top 50 Improved / Worsened Cases ───────────────────────────────────
    df_diff = df_bm.copy()
    df_diff['se_s13'] = se_s13
    df_diff['se_s14'] = se_s14
    df_diff['sse_reduction'] = se_s13 - se_s14  # Positive = improved
    df_diff['abs_err_s13'] = np.abs(y_true - y_s13)
    df_diff['abs_err_s14'] = np.abs(y_true - y_s14)
    df_diff['mae_reduction'] = df_diff['abs_err_s13'] - df_diff['abs_err_s14']

    # Attach metadata
    df_diff['pdb_id'] = [df_man.loc[m]['pdb_id'] if m in df_man.index else 'UNKNOWN' for m in df_diff['mutation_id']]
    df_diff['energy_confidence'] = [df_unc.loc[m]['energy_confidence'] if m in df_unc.index else 0.8 for m in df_diff['mutation_id']]
    df_diff['mechanism'] = [df_mech.loc[m]['primary_mechanism'] if m in df_mech.index else 'UNKNOWN' for m in df_diff['mutation_id']]
    df_diff['ood_safety_weight'] = [df_mech.loc[m]['ood_safety_weight'] if m in df_mech.index else 1.0 for m in df_diff['mutation_id']]

    df_improved = df_diff.sort_values(by='sse_reduction', ascending=False).head(50)
    df_worsened = df_diff.sort_values(by='sse_reduction', ascending=True).head(50)

    # Save both naming conventions for safety and convenience
    df_improved.to_csv("results/stage14/top50_improved.csv", index=False)
    df_improved.to_csv("results/stage14/top50_improved_cases.csv", index=False)
    df_worsened.to_csv("results/stage14/top50_worsened.csv", index=False)
    df_worsened.to_csv("results/stage14/top50_worsened_cases.csv", index=False)

    # ── 4. Stratified Error Analysis ──────────────────────────────────────────
    strat_records = []

    # Magnitude tier
    mag_bins = [
        ("Near-neutral (|ddG| < 0.5)", np.abs(y_true) < 0.5),
        ("Moderate (0.5 <= |ddG| < 2.0)", (np.abs(y_true) >= 0.5) & (np.abs(y_true) < 2.0)),
        ("Extreme (|ddG| >= 2.0)", np.abs(y_true) >= 2.0),
    ]

    for name, mask in mag_bins:
        if np.sum(mask) == 0:
            continue
        y_sub = y_true[mask]
        s13_sub = y_s13[mask]
        s14_sub = y_s14[mask]
        sst_sub = np.sum((y_sub - np.mean(y_sub)) ** 2)
        sse_s13_sub = np.sum((y_sub - s13_sub) ** 2)
        sse_s14_sub = np.sum((y_sub - s14_sub) ** 2)
        r2_s13_sub = 1.0 - (sse_s13_sub / sst_sub) if sst_sub > 1e-4 else 0.0
        r2_s14_sub = 1.0 - (sse_s14_sub / sst_sub) if sst_sub > 1e-4 else 0.0
        mae_s13_sub = np.mean(np.abs(y_sub - s13_sub))
        mae_s14_sub = np.mean(np.abs(y_sub - s14_sub))

        strat_records.append({
            'stratum_type': 'Magnitude Tier',
            'stratum_value': name,
            'count': int(np.sum(mask)),
            'r2_s13': round(float(r2_s13_sub), 4),
            'r2_s14': round(float(r2_s14_sub), 4),
            'delta_r2': round(float(r2_s14_sub - r2_s13_sub), 4),
            'mae_s13': round(float(mae_s13_sub), 4),
            'mae_s14': round(float(mae_s14_sub), 4),
            'delta_mae': round(float(mae_s14_sub - mae_s13_sub), 4),
            'sse_s13': round(float(sse_s13_sub), 4),
            'sse_s14': round(float(sse_s14_sub), 4),
            'delta_sse': round(float(sse_s14_sub - sse_s13_sub), 4),
        })

    # Mechanism
    for mech in np.unique(df_diff['mechanism']):
        mask = (df_diff['mechanism'] == mech).values
        if np.sum(mask) == 0:
            continue
        y_sub = y_true[mask]
        s13_sub = y_s13[mask]
        s14_sub = y_s14[mask]
        sst_sub = np.sum((y_sub - np.mean(y_sub)) ** 2)
        sse_s13_sub = np.sum((y_sub - s13_sub) ** 2)
        sse_s14_sub = np.sum((y_sub - s14_sub) ** 2)
        r2_s13_sub = 1.0 - (sse_s13_sub / sst_sub) if sst_sub > 1e-4 else 0.0
        r2_s14_sub = 1.0 - (sse_s14_sub / sst_sub) if sst_sub > 1e-4 else 0.0
        mae_s13_sub = np.mean(np.abs(y_sub - s13_sub))
        mae_s14_sub = np.mean(np.abs(y_sub - s14_sub))

        strat_records.append({
            'stratum_type': 'Mechanism',
            'stratum_value': mech,
            'count': int(np.sum(mask)),
            'r2_s13': round(float(r2_s13_sub), 4),
            'r2_s14': round(float(r2_s14_sub), 4),
            'delta_r2': round(float(r2_s14_sub - r2_s13_sub), 4),
            'mae_s13': round(float(mae_s13_sub), 4),
            'mae_s14': round(float(mae_s14_sub), 4),
            'delta_mae': round(float(mae_s14_sub - mae_s13_sub), 4),
            'sse_s13': round(float(sse_s13_sub), 4),
            'sse_s14': round(float(sse_s14_sub), 4),
            'delta_sse': round(float(sse_s14_sub - sse_s13_sub), 4),
        })

    df_strat = pd.DataFrame(strat_records)
    df_strat.to_csv("results/stage14/stage14_error_stratification.csv", index=False)
    df_diff.to_csv("results/stage14/stage14_error_analysis.csv", index=False)

    print(f"\nSaved Error Analysis & Bootstrap to:")
    print("  results/stage14/stage14_bootstrap.json")
    print("  results/stage14/top50_improved.csv")
    print("  results/stage14/top50_worsened.csv")
    print("  results/stage14/stage14_error_stratification.csv")
    print("  results/stage14/stage14_error_analysis.csv")
    print("=" * 80)
    print("STAGE 14 - STEP 13 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
