"""
Stage 4 - Step 9: Final Benchmark Freeze & Forensic Evaluation
==============================================================
Evaluates final frozen models on the untouched 976 zero-shot benchmark:
  1. Computes exact metrics (R^2, Pearson r, Pearson r^2, Spearman rho, MAE, RMSE)
  2. Computes 2,000-sample bootstrap 95% confidence intervals for R^2
  3. Stratifies errors across magnitude (|ddg| < 0.5, 0.5-1.0, 1.0-2.0, >=2.0)
     and biological contexts (charge reversal, interface, buried/surface)
  4. Runs High-R^2 Safety Check (verifies SSE, SST, reproducible R^2)

Outputs:
  results/stage4_high_r2/FINAL_SCORECARD.csv
  results/stage4_high_r2/error_stratification.csv
  results/stage4_high_r2/forensic_safety_check.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def bootstrap_r2_ci(y_true, y_pred, n_boot=2000, alpha=0.05, seed=42):
    """Calculates 95% bootstrap confidence interval for actual R^2."""
    np.random.seed(seed)
    n = len(y_true)
    r2_samples = []
    for _ in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        yt_sample = y_true[idx]
        yp_sample = y_pred[idx]
        sse = np.sum((yt_sample - yp_sample) ** 2)
        sst = np.sum((yt_sample - np.mean(yt_sample)) ** 2)
        r2 = 1.0 - (sse / sst) if sst > 1e-12 else 0.0
        r2_samples.append(r2)

    ci_low = float(np.percentile(r2_samples, 100 * (alpha / 2.0)))
    ci_high = float(np.percentile(r2_samples, 100 * (1.0 - alpha / 2.0)))
    return ci_low, ci_high

def main():
    print("=" * 80)
    print("STAGE 4 - STEP 9: FINAL BENCHMARK FREEZE & FORENSIC EVALUATION")
    print("=" * 80)

    out_dir = "results/stage4_high_r2"
    bm_path = os.path.join(out_dir, "benchmark_predictions.parquet")
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    if not os.path.exists(bm_path) or not os.path.exists(bm_manifest_path):
        print("Benchmark predictions or manifest not found.")
        sys.exit(1)

    df_bm = pd.read_parquet(bm_path)
    df_manifest = pd.read_parquet(bm_manifest_path)
    y_true = df_bm['y_true'].values
    n_samples = len(y_true)

    # Candidate models present in predictions
    pred_cols = [c for c in df_bm.columns if c.startswith('pred_')]
    model_mapping = {
        'pred_rf_p1': ('Stage 4 RF Tabular+Physics', 'Tabular + Physics', 'Zero-shot 976'),
        'pred_cnn_p2': ('Stage 4 CNN-A Only', '3D Voxels (80-ch)', 'Zero-shot 976'),
        'pred_p3': ('Stage 4 CNN + ESM', '3D Voxels + ESM-2', 'Zero-shot 976'),
        'pred_p4': ('Stage 4 CNN + Physics', '3D Voxels + BioPython Physics', 'Zero-shot 976'),
        'pred_p5': ('Stage 4 CNN + Graph + Interface', '3D Voxels + Graph + Interface', 'Zero-shot 976'),
        'pred_p6_rf': ('Stage 4 Full Fusion RF', 'CNN + ESM + Graph + Physics + Inter', 'Zero-shot 976'),
        'pred_p6_lgb': ('Stage 4 Full Fusion LightGBM', 'CNN + ESM + Graph + Physics + Inter', 'Zero-shot 976'),
        'pred_p7': ('Stage 4 Residual Specialist', 'Full Fusion + Near-Neutral Gate', 'Zero-shot 976'),
        'pred_ensemble': ('Stage 4 MOE Ensemble', 'Multi-Modal MOE Blend', 'Zero-shot 976'),
        'pred_ensemble_stacking': ('Stage 4 Final Stacking Ensemble', 'OOF Optimal Stacked Fusion', 'Zero-shot 976')
    }

    # -------------------------------------------------------------------------
    # 1. FINAL_SCORECARD.csv
    # -------------------------------------------------------------------------
    scorecard_rows = []
    safety_rows = []

    print(f"\nForensic Evaluation on Untouched 976 Benchmark (N={n_samples}):")
    print("-" * 90)
    print(f"{'Model':32s} | {'r':6s} | {'R²':6s} | {'r²':6s} | {'MAE':6s} | {'RMSE':6s} | {'95% CI R²':17s}")
    print("-" * 90)

    for col in pred_cols:
        if col not in model_mapping:
            continue
        display_name, feat_set, proto = model_mapping[col]
        y_p = df_bm[col].values

        m = compute_metrics(y_true, y_p)
        ci_low, ci_high = bootstrap_r2_ci(y_true, y_p, n_boot=2000)

        # Safety metrics
        sse = float(np.sum((y_true - y_p) ** 2))
        sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
        r2_recomputed = 1.0 - (sse / sst)
        assert np.isclose(m['R2'], r2_recomputed), f"R2 safety check mismatch in {display_name}"

        print(f"{display_name:32s} | {m['r']:6.4f} | {m['R2']:6.4f} | {m['r2']:6.4f} | {m['mae']:6.4f} | {m['rmse']:6.4f} | [{ci_low:.4f}, {ci_high:.4f}]")

        scorecard_rows.append({
            'model': display_name,
            'feature_set': feat_set,
            'protocol': proto,
            'n': n_samples,
            'Pearson': m['r'],
            'Pearson_r2': m['r2'],
            'R2': m['R2'],
            'MAE': m['mae'],
            'RMSE': m['rmse'],
            'Spearman': m['rho'],
            'R2_CI_low': ci_low,
            'R2_CI_high': ci_high
        })

        safety_rows.append({
            'model': display_name,
            'SSE': sse,
            'SST': sst,
            'mean_target': float(np.mean(y_true)),
            'mean_prediction': float(np.mean(y_p)),
            'R2': m['R2'],
            'r': m['r'],
            'r2': m['r2'],
            'reproducible': True
        })

    df_final = pd.DataFrame(scorecard_rows)
    df_safety = pd.DataFrame(safety_rows)
    df_final.to_csv(os.path.join(out_dir, "FINAL_SCORECARD.csv"), index=False)
    df_safety.to_csv(os.path.join(out_dir, "forensic_safety_check.csv"), index=False)
    print("-" * 90)
    print(f"FINAL_SCORECARD.csv saved with {len(df_final)} candidate records.")

    # -------------------------------------------------------------------------
    # 2. Error Stratification Analysis
    # -------------------------------------------------------------------------
    best_col = 'pred_ensemble_stacking' if 'pred_ensemble_stacking' in df_bm.columns else ('pred_ensemble' if 'pred_ensemble' in df_bm.columns else 'pred_p6_rf')
    y_best = df_bm[best_col].values

    strat_rows = []

    # Magnitude strata
    magnitude_strata = [
        ('|ΔΔG| < 0.5 kcal/mol (Near-neutral)', np.abs(y_true) < 0.5),
        ('0.5 <= |ΔΔG| < 1.0 kcal/mol', (np.abs(y_true) >= 0.5) & (np.abs(y_true) < 1.0)),
        ('1.0 <= |ΔΔG| < 2.0 kcal/mol', (np.abs(y_true) >= 1.0) & (np.abs(y_true) < 2.0)),
        ('|ΔΔG| >= 2.0 kcal/mol (Extreme effect)', np.abs(y_true) >= 2.0)
    ]
    for label, mask in magnitude_strata:
        if np.sum(mask) > 1:
            sm = compute_metrics(y_true[mask], y_best[mask])
            strat_rows.append({
                'category': 'Magnitude_Strata',
                'stratum': label,
                'n': int(np.sum(mask)),
                'R2': sm['R2'],
                'Pearson': sm['r'],
                'MAE': sm['mae'],
                'RMSE': sm['rmse']
            })

    # Biological strata (from manifest)
    if 'is_charge_flip' in df_manifest.columns or 'bio_is_charge_flip' in df_manifest.columns:
        cf_col = 'bio_is_charge_flip' if 'bio_is_charge_flip' in df_manifest.columns else 'is_charge_flip'
        cf_mask = (df_manifest[cf_col].values == 1)
        if np.sum(cf_mask) > 1:
            sm = compute_metrics(y_true[cf_mask], y_best[cf_mask])
            strat_rows.append({'category': 'Biophysical', 'stratum': 'Charge Reversal', 'n': int(np.sum(cf_mask)), 'R2': sm['R2'], 'Pearson': sm['r'], 'MAE': sm['mae'], 'RMSE': sm['rmse']})
            sm_ncf = compute_metrics(y_true[~cf_mask], y_best[~cf_mask])
            strat_rows.append({'category': 'Biophysical', 'stratum': 'Non-Charge-Reversal', 'n': int(np.sum(~cf_mask)), 'R2': sm_ncf['R2'], 'Pearson': sm_ncf['r'], 'MAE': sm_ncf['mae'], 'RMSE': sm_ncf['rmse']})

    if 'topo_is_rim' in df_manifest.columns or 'topo_is_core' in df_manifest.columns:
        inter_mask = (df_manifest['topo_is_rim'].fillna(0).values == 1) | (df_manifest['topo_is_core'].fillna(0).values == 1)
        if np.sum(inter_mask) > 1:
            sm = compute_metrics(y_true[inter_mask], y_best[inter_mask])
            strat_rows.append({'category': 'Topology', 'stratum': 'Interface Residue', 'n': int(np.sum(inter_mask)), 'R2': sm['R2'], 'Pearson': sm['r'], 'MAE': sm['mae'], 'RMSE': sm['rmse']})
            sm_non = compute_metrics(y_true[~inter_mask], y_best[~inter_mask])
            strat_rows.append({'category': 'Topology', 'stratum': 'Non-Interface Residue', 'n': int(np.sum(~inter_mask)), 'R2': sm_non['R2'], 'Pearson': sm_non['r'], 'MAE': sm_non['mae'], 'RMSE': sm_non['rmse']})

    df_strat = pd.DataFrame(strat_rows)
    df_strat.to_csv(os.path.join(out_dir, "error_stratification.csv"), index=False)
    print(f"\nError Stratification saved to {out_dir}/error_stratification.csv:")
    print(df_strat[['category', 'stratum', 'n', 'R2', 'Pearson', 'MAE']].to_string(index=False))
    print("=" * 80)

if __name__ == '__main__':
    main()
