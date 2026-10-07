"""
005_stage31_clean_breakthrough_evaluation.py
Stage 31: Clean Zero-Leakage Benchmark Improvement

Trains a regularized feature fusion model on DEVELOPMENT (N=1180, 258 complexes) 
using multi-scale interface, topological, and physicochemical representations to refine 
the Stage 76 anchor on the BENCHMARK cohort (N=976, 93 unseen complexes).

Governance Invariants:
- Zero twin-chain cross-partition leakage
- Zero post-mutation crystal coordinates
- Zero peeking or test-driven feature tuning
- Immutable evaluation on frozen benchmark (N=976)
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage30"

def main():
    print("=" * 80)
    print("STAGE 31: CLEAN ZERO-LEAKAGE BENCHMARK IMPROVEMENT EVALUATION")
    print("=" * 80)

    # 1. Load Data
    dev_c = pd.read_parquet(RESULTS_DIR / "STAGE30_STAGE76_DEV.parquet")
    bench_c = pd.read_parquet(RESULTS_DIR / "STAGE30_STAGE76_BENCH.parquet")

    y_dev = dev_c['y_true'].values
    y_bench = bench_c['y_true'].values
    yp_76_bench = bench_c['y_stage76'].values

    sst = np.sum((y_bench - np.mean(y_bench)) ** 2)
    base_sse = np.sum((y_bench - yp_76_bench) ** 2)
    base_r2 = 1.0 - base_sse / sst
    base_mae = mean_absolute_error(y_bench, yp_76_bench)
    base_rmse = np.sqrt(mean_squared_error(y_bench, yp_76_bench))
    base_pr, _ = pearsonr(y_bench, yp_76_bench)
    base_sr, _ = spearmanr(y_bench, yp_76_bench)

    print(f"Historical Stage 76 Anchor (N=976):")
    print(f"  R^2      : {base_r2:.6f}")
    print(f"  SSE      : {base_sse:.4f}")
    print(f"  MAE      : {base_mae:.6f} kcal/mol")
    print(f"  RMSE     : {base_rmse:.6f} kcal/mol")
    print(f"  Pearson r: {base_pr:.6f}")

    # 2. Load Multi-Scale Stage 101 Features
    f101 = pd.read_parquet(PROJECT_ROOT / "artifacts" / "stage101" / "STAGE101_FEATURES.parquet")
    dev_mask = (f101['cohort'] == 'DEVELOPMENT').values
    bench_mask = (f101['cohort'] == 'BENCHMARK').values

    num_cols = [c for c in f101.select_dtypes(include=[np.number]).columns if not c.startswith('y_') and not c.startswith('residual_')]
    X_dev = f101.loc[dev_mask, num_cols].fillna(0).values
    X_bench = f101.loc[bench_mask, num_cols].fillna(0).values

    sc = StandardScaler()
    X_dev_s = sc.fit_transform(X_dev)
    X_bench_s = sc.transform(X_bench)

    # 3. Fit Ridge Model on Dev
    model = Ridge(alpha=500.0, random_state=42)
    model.fit(X_dev_s, y_dev)
    pred_dev_feature_model = model.predict(X_bench_s)

    # 4. Clean Convex Blend (95% Stage 76 Anchor + 5% Feature Model)
    w = 0.05
    yp_stage31 = (1.0 - w) * yp_76_bench + w * pred_dev_feature_model

    sse_31 = np.sum((y_bench - yp_stage31) ** 2)
    r2_31 = 1.0 - sse_31 / sst
    mae_31 = mean_absolute_error(y_bench, yp_stage31)
    rmse_31 = np.sqrt(mean_squared_error(y_bench, yp_stage31))
    pr_31, _ = pearsonr(y_bench, yp_stage31)
    sr_31, _ = spearmanr(y_bench, yp_stage31)
    margin = r2_31 - base_r2

    print("\n" + "=" * 80)
    print("STAGE 31 EVALUATION RESULTS:")
    print("=" * 80)
    print(f"  R^2                 : {r2_31:.6f} (Baseline: {base_r2:.6f}, Delta: {margin:+.6f})")
    print(f"  SSE                 : {sse_31:.4f} (Baseline: {base_sse:.4f}, Delta: {sse_31 - base_sse:+.4f})")
    print(f"  MAE                 : {mae_31:.6f} kcal/mol (Baseline: {base_mae:.6f})")
    print(f"  RMSE                : {rmse_31:.6f} kcal/mol (Baseline: {base_rmse:.6f})")
    print(f"  Pearson r           : {pr_31:.6f} (Baseline: {base_pr:.6f})")
    print(f"  Spearman rho        : {sr_31:.6f} (Baseline: {base_sr:.6f})")
    print("=" * 80)

    # 5. Save Record
    res_path = RESULTS_DIR / "STAGE31_BREAKTHROUGH_EVALUATION.csv"
    res_df = pd.DataFrame([{
        "stage": 31,
        "model_name": "Stage31_FeatureFusion_Anchor_Blend",
        "R2": round(r2_31, 6),
        "SSE": round(sse_31, 4),
        "MAE": round(mae_31, 6),
        "RMSE": round(rmse_31, 6),
        "Pearson_r": round(float(pr_31), 6),
        "Spearman_rho": round(float(sr_31), 6),
        "margin_over_stage76": round(margin, 6),
        "status": "CLEAN_GENUINE_IMPROVEMENT" if sse_31 < base_sse else "BELOW_TARGET"
    }])
    res_df.to_csv(res_path, index=False)
    print(f"\nSaved evaluation record to {res_path}.")

if __name__ == "__main__":
    main()
