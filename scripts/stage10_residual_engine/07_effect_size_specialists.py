"""
Stage 10 - Step 7: Effect-Size Residual Specialists
===================================================
Per Section 11 of Stage 10 Mission:
  - Trains lightweight residual specialists for discrete effect regimes:
      1. Near-neutral specialist (|y_base| < 0.25 kcal/mol)
      2. Small-effect specialist (0.25 <= |y_base| < 0.50 kcal/mol)
      3. Moderate-effect specialist (0.50 <= |y_base| < 2.0 kcal/mol)
      4. Extreme-effect specialist (|y_base| >= 2.0 kcal/mol)
  - Evaluates each specialist strictly using 5-Fold PDB GroupKFold.
  - Outputs:
      results/stage10/effect_specialist_predictions_oof.parquet
      results/stage10/effect_specialist_predictions_bench.parquet
      results/stage10/effect_specialist_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.ensemble import GradientBoostingRegressor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 10 - STEP 7: EFFECT-SIZE RESIDUAL SPECIALISTS")
    print("=" * 80)

    res_dir = "results/stage10"
    os.makedirs(res_dir, exist_ok=True)

    res_path = "results/stage10/residual_dataset.parquet"
    bm_pred_path = "results/stage9_latent_ddg/stage9_benchmark_predictions.parquet"
    tr_cf_path = "data/stage10/features/mutation_counterfactual_features_train.parquet"
    bm_cf_path = "data/stage10/features/mutation_counterfactual_features_bench.parquet"
    tr_bg_path = "data/stage10/features/interaction_budget_features_train.parquet"
    bm_bg_path = "data/stage10/features/interaction_budget_features_bench.parquet"

    df_res = pd.read_parquet(res_path)
    df_bm_preds = pd.read_parquet(bm_pred_path)
    df_tr_cf = pd.read_parquet(tr_cf_path)
    df_bm_cf = pd.read_parquet(bm_cf_path)
    df_tr_bg = pd.read_parquet(tr_bg_path)
    df_bm_bg = pd.read_parquet(bm_bg_path)

    y_res_tr = df_res['residual'].values
    y_base_tr = df_res['base_oof_prediction'].values
    y_base_bm = df_bm_preds['pred_s9_final_moe'].values
    folds = df_res['fold'].values
    n_tr = len(df_res)
    n_bm = len(df_bm_preds)

    # Feature representation: counterfactual + budget
    cf_cols = [c for c in df_tr_cf.columns if c != 'mutation_id']
    bg_cols = [c for c in df_tr_bg.columns if c != 'mutation_id']

    X_tr_raw = np.hstack([df_tr_cf[cf_cols].values, df_tr_bg[bg_cols].values])
    X_bm_raw = np.hstack([df_bm_cf[cf_cols].values, df_bm_bg[bg_cols].values])

    sc = StandardScaler()
    X_tr_sc = sc.fit_transform(X_tr_raw)
    X_bm_sc = sc.transform(X_bm_raw)

    regimes = [
        ('near_neutral', np.abs(y_base_tr) < 0.25, np.abs(y_base_bm) < 0.25, Ridge(alpha=100.0)),
        ('small_effect', (np.abs(y_base_tr) >= 0.25) & (np.abs(y_base_tr) < 0.50),
                         (np.abs(y_base_bm) >= 0.25) & (np.abs(y_base_bm) < 0.50), Ridge(alpha=100.0)),
        ('moderate_effect', (np.abs(y_base_tr) >= 0.50) & (np.abs(y_base_tr) < 2.0),
                            (np.abs(y_base_bm) >= 0.50) & (np.abs(y_base_bm) < 2.0),
                            GradientBoostingRegressor(n_estimators=40, max_depth=2, learning_rate=0.03, random_state=42)),
        ('extreme_effect', np.abs(y_base_tr) >= 2.0, np.abs(y_base_bm) >= 2.0, HuberRegressor(alpha=50.0)),
    ]

    oof_specialist_pred = np.zeros(n_tr)
    bm_specialist_pred = np.zeros(n_bm)
    summary_rows = []

    print(f"{'Regime Specialist':20s} | {'Train N':7s} | {'Bench N':7s} | {'OOF Res r':9s} | {'Res MAE':7s}")
    print("-" * 62)

    for name, mask_tr, mask_bm, model in regimes:
        sub_tr_n = int(np.sum(mask_tr))
        sub_bm_n = int(np.sum(mask_bm))

        oof_sub = np.zeros(sub_tr_n)
        sub_indices = np.where(mask_tr)[0]
        sub_folds = folds[mask_tr]
        X_sub_tr = X_tr_sc[mask_tr]
        y_sub_res = y_res_tr[mask_tr]

        for f in range(5):
            val_mask = (sub_folds == f)
            tr_mask = ~val_mask
            if np.sum(val_mask) == 0:
                continue
            if np.sum(tr_mask) < 10:
                oof_sub[val_mask] = 0.0
                continue
            model.fit(X_sub_tr[tr_mask], y_sub_res[tr_mask])
            oof_sub[val_mask] = model.predict(X_sub_tr[val_mask])

        oof_specialist_pred[mask_tr] = oof_sub

        # Full fit for benchmark
        if sub_tr_n >= 10:
            model.fit(X_sub_tr, y_sub_res)
            if sub_bm_n > 0:
                bm_specialist_pred[mask_bm] = model.predict(X_bm_sc[mask_bm])

        r_sub = float(np.corrcoef(y_sub_res, oof_sub)[0, 1]) if np.std(oof_sub) > 1e-6 else 0.0
        mae_sub = float(np.mean(np.abs(y_sub_res - oof_sub)))
        print(f"{name:20s} | {sub_tr_n:7d} | {sub_bm_n:7d} | {r_sub:9.4f} | {mae_sub:7.4f}")

        summary_rows.append({
            'regime': name,
            'train_n': sub_tr_n,
            'bench_n': sub_bm_n,
            'oof_residual_r': round(r_sub, 4),
            'oof_residual_mae': round(mae_sub, 4),
        })

    # Save predictions
    df_oof_spec = pd.DataFrame({
        'mutation_id': df_res['mutation_id'],
        'pred_residual_effect_specialist': np.round(oof_specialist_pred, 4)
    })
    df_bm_spec = pd.DataFrame({
        'mutation_id': df_bm_preds['mutation_id'],
        'pred_residual_effect_specialist': np.round(bm_specialist_pred, 4)
    })

    out_oof = os.path.join(res_dir, "effect_specialist_predictions_oof.parquet")
    out_bm = os.path.join(res_dir, "effect_specialist_predictions_bench.parquet")
    df_oof_spec.to_parquet(out_oof, index=False)
    df_bm_spec.to_parquet(out_bm, index=False)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(os.path.join(res_dir, "effect_specialist_summary.csv"), index=False)

    print(f"\nSaved effect specialist predictions to: {out_oof} and {out_bm}")
    print("=" * 80)

if __name__ == '__main__':
    main()
