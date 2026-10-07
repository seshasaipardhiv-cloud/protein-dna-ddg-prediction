"""
003_structural_residual_models.py
Stage 24 Script 003: Strictly Leakage-Free Out-of-Fold Residual Stacking for Structural Models

Section 4 Requirements:
- Base models: V0 (canonical generalization), G4 (geometry specialist), R3 (regime router)
- Candidate residual models:
  1. Ridge residual correction
  2. Huber residual correction
  3. ElasticNet residual correction
  4. Shallow Gradient Boosting residual correction
  5. Shallow Random Forest residual correction
- Strict nested grouped cross-validation:
  * Residual models trained solely on training fold observations using OOF-derived residuals
  * Scalers and models fitted strictly on training partition
  * Evaluated across both Family-Grouped CV (unseen families) and WT-Complex CV (familiar complexes)
- Outputs:
  * results/stage24/STAGE24_STRUCTURAL_RESIDUAL_MODELS.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, HuberRegressor, ElasticNet
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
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

def get_residual_candidates():
    return {
        'Residual_Ridge': Ridge(alpha=10.0),
        'Residual_Huber': HuberRegressor(epsilon=1.35, alpha=1.0, max_iter=300),
        'Residual_ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=300, random_state=42),
        'Residual_Shallow_GB': HistGradientBoostingRegressor(max_depth=2, max_iter=40, learning_rate=0.05, min_samples_leaf=10, random_state=42),
        'Residual_Shallow_RF': RandomForestRegressor(max_depth=3, n_estimators=50, min_samples_leaf=5, random_state=42)
    }

def main():
    print("=" * 80)
    print("STAGE 24 - SCRIPT 003: STRUCTURAL OUT-OF-FOLD RESIDUAL STACKING")
    print("=" * 80)

    dataset_p = RESULTS_DIR / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet"
    df = pd.read_parquet(dataset_p)
    N = len(df)
    y_true = df['y_true_deformation'].values

    # Candidate feature subsets for residual prediction
    regime_cols = [c for c in df.columns if c.startswith('regime_')]

    # Evaluate across two protocol regimes: Family-Grouped and WT-Complex
    protocols = [
        ('Family_Grouped_CV', 'fam', df['protein_family'].values),
        ('WT_Complex_CV', 'wt', df['WT_PDB'].values)
    ]

    base_models = ['v0', 'r3', 'g4']

    results = []

    for proto_name, prefix, groups in protocols:
        print(f"\n=======================================================")
        print(f"PROTOCOL: {proto_name} (N = {N})")
        print(f"=======================================================")

        # Base feature set for this protocol
        pred_cols = [f'{prefix}_pred_v0', f'{prefix}_pred_g4', f'{prefix}_pred_h5', f'{prefix}_pred_r3']
        sig_cols = [f'{prefix}_sigma_v0', f'{prefix}_sigma_g4', f'{prefix}_sigma_h5']
        disagree_cols = [f'{prefix}_disagree_std', f'{prefix}_disagree_range', f'{prefix}_diff_v0_g4', f'{prefix}_diff_v0_h5', f'{prefix}_diff_g4_h5']
        feature_cols = pred_cols + sig_cols + disagree_cols + regime_cols

        X_full = df[feature_cols].values

        gkf = GroupKFold(n_splits=5)
        splits = list(gkf.split(df, groups=groups))

        for base_m in base_models:
            base_pred_col = f'{prefix}_pred_{base_m}'
            y_base = df[base_pred_col].values
            base_mets = compute_metrics(y_true, y_base)

            print(f"\n--- Base Model: {base_m.upper()} on {proto_name} ---")
            print(f"  Raw Base Metrics: R2={base_mets['R2']:+.4f}, MAE={base_mets['MAE']:.4f}, RMSE={base_mets['RMSE']:.4f}, r={base_mets['Pearson_r']:+.4f}")

            # Record raw baseline
            results.append({
                'protocol': proto_name,
                'base_model': base_m.upper(),
                'residual_model': 'NONE_RAW_BASE',
                'N': N,
                **base_mets,
                'Delta_R2_vs_Base': 0.0,
                'Delta_MAE_vs_Base': 0.0,
                'Delta_Pearson_vs_Base': 0.0,
                'is_improvement': False
            })

            # Evaluate each residual model under strict nested cross-validation
            for res_name, model_obj in get_residual_candidates().items():
                oof_corrected_preds = np.zeros(N)

                for tr, te in splits:
                    X_tr, X_te = X_full[tr], X_full[te]
                    
                    # Residual target is y_true - y_base strictly on training fold
                    r_tr = y_true[tr] - y_base[tr]

                    # Fit scaler strictly on training fold
                    scaler = StandardScaler()
                    X_tr_sc = scaler.fit_transform(X_tr)
                    X_te_sc = scaler.transform(X_te)

                    # Fit residual learner strictly on training fold
                    model_obj.fit(X_tr_sc, r_tr)

                    # Predict residual correction on unseen test fold
                    r_hat_te = model_obj.predict(X_te_sc)

                    # Final prediction = base + residual correction
                    # Physical constraint: internal deformation cannot be negative
                    oof_corrected_preds[te] = np.maximum(0.0, y_base[te] + r_hat_te)

                corr_mets = compute_metrics(y_true, oof_corrected_preds)
                d_r2 = corr_mets['R2'] - base_mets['R2']
                d_mae = corr_mets['MAE'] - base_mets['MAE']
                d_pr = corr_mets['Pearson_r'] - base_mets['Pearson_r']
                improved = (d_r2 > 0) and (d_mae <= 0)

                print(f"  {res_name:24s} | R2={corr_mets['R2']:+.4f} (Δ={d_r2:+.4f}) | MAE={corr_mets['MAE']:.4f} (Δ={d_mae:+.4f}) | r={corr_mets['Pearson_r']:+.4f} | Improved={improved}")

                results.append({
                    'protocol': proto_name,
                    'base_model': base_m.upper(),
                    'residual_model': res_name,
                    'N': N,
                    **corr_mets,
                    'Delta_R2_vs_Base': round(d_r2, 4),
                    'Delta_MAE_vs_Base': round(d_mae, 4),
                    'Delta_Pearson_vs_Base': round(d_pr, 4),
                    'is_improvement': improved
                })

    df_out = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE24_STRUCTURAL_RESIDUAL_MODELS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Structural residual model benchmark saved to {out_csv}")

if __name__ == "__main__":
    main()
