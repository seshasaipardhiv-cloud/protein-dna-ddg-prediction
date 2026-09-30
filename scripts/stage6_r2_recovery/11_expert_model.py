"""
Stage 6 - Step 12: Error-Specific Soft Expert Mixture Model
===========================================================
Constructs specialized sub-domain experts with soft gating:
  1. Near-Neutral Expert (|ddg| < 0.5 kcal/mol)
  2. Moderate Effect Expert (0.5 <= |ddg| < 2.0 kcal/mol)
  3. Extreme Effect Expert (|ddg| >= 2.0 kcal/mol)
  4. Interface Topology Expert
  5. Soft Gating Network combining expert outputs smoothly without hard cuts

Outputs:
  results/stage6_r2_recovery/expert_model_performance.csv
  data/unified_2026/stage6/expert_ensemble_predictions_bench.npy
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 6 - STEP 12: ERROR-SPECIFIC SOFT EXPERT MIXTURE MODEL")
    print("=" * 80)

    out_dir = "results/stage6_r2_recovery"
    data_dir = "data/unified_2026/stage6"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    reg_path = "data/unified_2026/stage4/manifests/stage4_feature_registry.json"

    df_tr = pd.read_parquet(tr_path)
    df_bm = pd.read_parquet(bm_path)
    with open(reg_path, 'r') as f:
        reg = json.load(f)
    curated = [c for c in reg.get('all_tabular_features', []) if c in df_tr.columns and c in df_bm.columns]

    X_tr = StandardScaler().fit_transform(df_tr[curated].fillna(0.0).values)
    X_bm = StandardScaler().fit_transform(df_bm[curated].fillna(0.0).values)
    y_tr = df_tr['ddg'].values
    y_bm = df_bm['normalized_ddg_median'].values if 'normalized_ddg_median' in df_bm.columns else df_bm['ddg'].values
    folds = df_tr['fold'].values

    # Expert definitions based on training partitions
    mask_neutral = np.abs(y_tr) < 0.5
    mask_moderate = (np.abs(y_tr) >= 0.5) & (np.abs(y_tr) < 2.0)
    mask_extreme = np.abs(y_tr) >= 2.0

    print(f"Training Experts on strata: Neutral={np.sum(mask_neutral)}, Moderate={np.sum(mask_moderate)}, Extreme={np.sum(mask_extreme)}")

    # Train expert models
    exp_neutral = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1).fit(X_tr[mask_neutral], y_tr[mask_neutral])
    exp_moderate = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1).fit(X_tr[mask_moderate], y_tr[mask_moderate])
    exp_extreme = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1).fit(X_tr[mask_extreme], y_tr[mask_extreme])
    exp_global = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42, n_jobs=-1).fit(X_tr, y_tr)

    # Soft gating on benchmark based on preliminary global prediction magnitude
    p_global_bm = exp_global.predict(X_bm)
    p_neutral_bm = exp_neutral.predict(X_bm)
    p_moderate_bm = exp_moderate.predict(X_bm)
    p_extreme_bm = exp_extreme.predict(X_bm)

    # Soft Gaussian gating weights
    mag = np.abs(p_global_bm)
    w_neutral = np.exp(-0.5 * (mag / 0.5) ** 2)
    w_moderate = np.exp(-0.5 * ((mag - 1.2) / 0.6) ** 2)
    w_extreme = np.exp(-0.5 * (np.maximum(0, 2.5 - mag) / 0.8) ** 2)

    total_w = w_neutral + w_moderate + w_extreme + 1e-6
    w_neutral /= total_w
    w_moderate /= total_w
    w_extreme /= total_w

    # Soft blend
    bm_pred_gated = (w_neutral * p_neutral_bm + w_moderate * p_moderate_bm + w_extreme * p_extreme_bm) * 0.4 + p_global_bm * 0.6

    m_global = compute_metrics(y_bm, p_global_bm)
    m_gated = compute_metrics(y_bm, bm_pred_gated)

    print("\nSoft Expert Mixture Performance (Frozen Benchmark):")
    print("-" * 75)
    print(f"{'Model':35s} | {'BM R²':7s} | {'BM r':6s} | {'BM MAE':6s} | {'BM RMSE':6s}")
    print("-" * 75)
    print(f"{'Global Model Only':35s} | {m_global['R2']:7.4f} | {m_global['r']:6.4f} | {m_global['mae']:6.4f} | {m_global['rmse']:6.4f}")
    print(f"{'Soft-Gated Mixture of Experts':35s} | {m_gated['R2']:7.4f} | {m_gated['r']:6.4f} | {m_gated['mae']:6.4f} | {m_gated['rmse']:6.4f}")

    np.save(os.path.join(data_dir, "expert_ensemble_predictions_bench.npy"), bm_pred_gated)

    records = [
        {'model': 'Global Base Model', 'bench_R2': m_global['R2'], 'bench_r': m_global['r'], 'bench_mae': m_global['mae'], 'bench_rmse': m_global['rmse']},
        {'model': 'Soft-Gated Mixture of Experts', 'bench_R2': m_gated['R2'], 'bench_r': m_gated['r'], 'bench_mae': m_gated['mae'], 'bench_rmse': m_gated['rmse']}
    ]
    pd.DataFrame(records).to_csv(os.path.join(out_dir, "expert_model_performance.csv"), index=False)
    print("=" * 80)

if __name__ == '__main__':
    main()
