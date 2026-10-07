"""
007_target_transform.py
Stage 24 Script 007: Structural Target Transformation Forensics

Section 8 Requirements:
- Investigate whether heavy-tail deformation benefits from target transformations:
  1. Raw y
  2. Square root transform: y' = sqrt(y), inverse: y = (y')^2
  3. Log1p transform: y' = log(1 + y), inverse: y = exp(y') - 1
  4. Yeo-Johnson power transform: fitted strictly on training data
  5. Robust Huber weighting / soft winsorization
- Strict physical evaluation:
  * Transformations fitted on training data only
  * Predictions inverse-transformed back to physical Angstroms
  * R^2 and MAE computed strictly on original physical scale
- Output: results/stage24/STAGE24_TARGET_TRANSFORMS.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage24"

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-8 else 0.0
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4),
        'R2': round(r2, 4),
        'Pearson_r': round(float(pr), 4),
        'Spearman_rho': round(float(sr), 4)
    }

def main():
    print("=" * 80)
    print("STAGE 24 - SCRIPT 007: TARGET TRANSFORMATION FORENSICS")
    print("=" * 80)

    dataset_p = RESULTS_DIR / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet"
    df = pd.read_parquet(dataset_p)
    N = len(df)
    y_true = df['y_true_deformation'].values

    # Feature space: expert predictions + uncertainties + regime features
    regime_cols = [c for c in df.columns if c.startswith('regime_')]

    transforms = [
        '1_Raw_Target',
        '2_Sqrt_Transform',
        '3_Log1p_Transform',
        '4_Yeo_Johnson_Power',
        '5_Huber_Winsorized_Target'
    ]

    protocols = [
        ('Family_Grouped_CV', 'fam', df['protein_family'].values),
        ('WT_Complex_CV', 'wt', df['WT_PDB'].values)
    ]

    records = []

    for proto_name, prefix, groups in protocols:
        print(f"\n--- Protocol: {proto_name} ---")
        feature_cols = [f'{prefix}_pred_v0', f'{prefix}_pred_g4', f'{prefix}_sigma_v0', f'{prefix}_sigma_g4'] + regime_cols
        X_mat = df[feature_cols].values

        gkf = GroupKFold(n_splits=5)
        splits = list(gkf.split(df, groups=groups))

        for t_name in transforms:
            oof_preds = np.zeros(N)

            for tr, te in splits:
                X_tr, X_te = X_mat[tr], X_mat[te]
                y_tr = y_true[tr]

                sc = StandardScaler()
                X_tr_sc = sc.fit_transform(X_tr)
                X_te_sc = sc.transform(X_te)

                if t_name == '1_Raw_Target':
                    y_tr_t = y_tr
                    model = HistGradientBoostingRegressor(max_depth=3, max_iter=40, random_state=42)
                    model.fit(X_tr_sc, y_tr_t)
                    pred_raw = model.predict(X_te_sc)
                    oof_preds[te] = np.maximum(0.0, pred_raw)

                elif t_name == '2_Sqrt_Transform':
                    y_tr_t = np.sqrt(np.maximum(0.0, y_tr))
                    model = HistGradientBoostingRegressor(max_depth=3, max_iter=40, random_state=42)
                    model.fit(X_tr_sc, y_tr_t)
                    pred_t = model.predict(X_te_sc)
                    # Inverse transform: square
                    oof_preds[te] = np.maximum(0.0, pred_t) ** 2

                elif t_name == '3_Log1p_Transform':
                    y_tr_t = np.log1p(np.maximum(0.0, y_tr))
                    model = HistGradientBoostingRegressor(max_depth=3, max_iter=40, random_state=42)
                    model.fit(X_tr_sc, y_tr_t)
                    pred_t = model.predict(X_te_sc)
                    # Inverse transform: expm1
                    oof_preds[te] = np.expm1(np.maximum(0.0, pred_t))

                elif t_name == '4_Yeo_Johnson_Power':
                    pt = PowerTransformer(method='yeo-johnson', standardize=False)
                    y_tr_t = pt.fit_transform(y_tr.reshape(-1, 1)).flatten()
                    model = HistGradientBoostingRegressor(max_depth=3, max_iter=40, random_state=42)
                    model.fit(X_tr_sc, y_tr_t)
                    pred_t = model.predict(X_te_sc).reshape(-1, 1)
                    # Inverse transform back to physical coordinates
                    pred_inv = pt.inverse_transform(pred_t).flatten()
                    oof_preds[te] = np.maximum(0.0, pred_inv)

                elif t_name == '5_Huber_Winsorized_Target':
                    q95 = np.percentile(y_tr, 95)
                    y_tr_t = np.clip(y_tr, 0.0, q95)
                    model = HistGradientBoostingRegressor(max_depth=3, max_iter=40, random_state=42)
                    model.fit(X_tr_sc, y_tr_t)
                    pred_t = model.predict(X_te_sc)
                    oof_preds[te] = np.maximum(0.0, pred_t)

            mets = compute_metrics(y_true, oof_preds)
            print(f"  {t_name:28s} | R2={mets['R2']:+.4f} | MAE={mets['MAE']:.4f} A | r={mets['Pearson_r']:+.4f}")
            records.append({
                'protocol': proto_name,
                'transform_name': t_name,
                'N': N,
                **mets,
                'Delta_R2_vs_V0': round(mets['R2'] - (0.2409 if prefix == 'fam' else 0.4239), 4)
            })

    df_out = pd.DataFrame(records)
    out_csv = RESULTS_DIR / "STAGE24_TARGET_TRANSFORMS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Target transformation forensics saved to {out_csv}")

if __name__ == "__main__":
    main()
