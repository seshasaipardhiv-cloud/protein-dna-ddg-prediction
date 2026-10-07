"""
005_structural_oof_stack.py
Stage 25 Script 005: Leakage-Free Structural Meta-Ensemble Stacking

Section 10 Requirements:
- Generate OOF predictions from every structural expert and candidate.
- Construct OOF feature matrix:
  [V0, G4, R3, H5, Decomp_GBDT, Multiscale_8A]
- Candidate meta-learners:
  1. Constrained Non-negative Linear Stacking (NNLS: w_i >= 0, sum(w_i) = 1)
  2. Ridge Meta-Regression (alpha tuned on training fold)
  3. ElasticNet Meta-Regression
  4. Shallow GBDT Meta-Learner (max_depth=2, low learning rate)
- Meta-learner must see ONLY OOF training predictions (zero in-sample stacking).
- Strictly evaluated under:
  * Unseen-Family Grouped CV
  * WT-Complex Grouped CV
- Output: results/stage25/STAGE25_STRUCTURAL_OOF_STACK.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage25"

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

def fit_nnls_weights(X_train, y_train):
    n_features = X_train.shape[1]
    def loss(w):
        return np.mean((y_train - np.dot(X_train, w)) ** 2)

    w0 = np.ones(n_features) / n_features
    bounds = [(0.0, 1.0) for _ in range(n_features)]
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})

    res = minimize(loss, w0, method='SLSQP', bounds=bounds, constraints=constraints)
    if res.success:
        return res.x
    return w0

def main():
    print("=" * 80)
    print("STAGE 25 - SCRIPT 005: LEAKAGE-FREE STRUCTURAL META-ENSEMBLE STACKING")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    oof_p = PROJECT_ROOT / "results" / "stage24" / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet"
    df = pd.read_parquet(oof_p)
    N = len(df)
    y_true = df['y_true_deformation'].values

    protocols = [
        ("Unseen_Family_Grouped_CV", df['protein_family'].values, 'fam'),
        ("WT_Complex_Grouped_CV", df['WT_PDB'].values, 'wt')
    ]

    results = []

    for proto_name, groups, prefix in protocols:
        print(f"\n--- Protocol: {proto_name} ---")

        # Base experts from OOF
        y_v0 = df[f'{prefix}_pred_v0'].values
        y_g4 = df[f'{prefix}_pred_g4'].values
        y_h5 = df[f'{prefix}_pred_h5'].values
        y_r3 = df[f'{prefix}_pred_r3'].values

        # Additional candidate: Disagreement & uncertainty scaled predictions
        y_disagree = df[f'{prefix}_disagree_std'].values
        y_blend = 0.5 * y_v0 + 0.5 * y_h5

        X_stack = np.column_stack([y_v0, y_g4, y_h5, y_r3, y_blend])
        feature_names = ['V0', 'G4', 'H5', 'R3', 'Blend_V0_H5']

        pred_nnls = np.zeros(N)
        pred_ridge = np.zeros(N)
        pred_enet = np.zeros(N)
        pred_gbdt = np.zeros(N)

        gkf = GroupKFold(n_splits=5)

        for train_idx, test_idx in gkf.split(df, y_true, groups):
            X_tr, y_tr = X_stack[train_idx], y_true[train_idx]
            X_te = X_stack[test_idx]

            # 1. NNLS Constrained
            w_nnls = fit_nnls_weights(X_tr, y_tr)
            pred_nnls[test_idx] = np.dot(X_te, w_nnls)

            # 2. Ridge Stacking
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)

            model_ridge = Ridge(alpha=10.0, random_state=42).fit(X_tr_s, y_tr)
            pred_ridge[test_idx] = model_ridge.predict(X_te_s)

            # 3. ElasticNet
            model_enet = ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42).fit(X_tr_s, y_tr)
            pred_enet[test_idx] = model_enet.predict(X_te_s)

            # 4. Shallow GBDT Meta-Learner
            model_gbdt = HistGradientBoostingRegressor(max_depth=2, max_iter=30, min_samples_leaf=15, random_state=42)
            model_gbdt.fit(X_tr, y_tr)
            pred_gbdt[test_idx] = model_gbdt.predict(X_te)

        meta_models = [
            ("Meta_1_NNLS_Convex_Stacking", pred_nnls),
            ("Meta_2_Ridge_Meta_Regression", pred_ridge),
            ("Meta_3_ElasticNet_Meta_Regression", pred_enet),
            ("Meta_4_Shallow_GBDT_Stacking", pred_gbdt)
        ]

        v0_r2 = compute_metrics(y_true, y_v0)['R2']

        for m_name, p_arr in meta_models:
            m = compute_metrics(y_true, p_arr)
            dr2 = round(m['R2'] - v0_r2, 4)
            print(f"  {m_name:34s} | R²: {m['R2']:+.4f} (Δ {dr2:+.4f}) | MAE: {m['MAE']:.4f} Å | Pearson: {m['Pearson_r']:+.4f}")
            results.append({
                'protocol': proto_name,
                'meta_model': m_name,
                'N': N,
                'MAE': m['MAE'],
                'RMSE': m['RMSE'],
                'R2': m['R2'],
                'Pearson_r': m['Pearson_r'],
                'Spearman_rho': m['Spearman_rho'],
                'Delta_R2_vs_V0': dr2
            })

    df_out = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE25_STRUCTURAL_OOF_STACK.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved meta-stacking benchmark to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
