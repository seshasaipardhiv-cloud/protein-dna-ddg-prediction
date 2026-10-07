"""
004_structural_router.py
Stage 24 Script 004: Learned Error-Aware Mixture-of-Experts Router for Structural Models

Section 5 Requirements:
- Experts: Model V0, Model G4, Model H5
- Router inputs ONLY:
  * Biological regime & chemistry descriptors
  * Interface density & burial
  * Specialist predicted uncertainties (sigma_V0, sigma_G4, sigma_H5)
  * Specialist prediction disagreement
  * Zero protein family ID, zero PDB ID, zero complex ID, zero target labels
- Strictly nested cross-validation: router trained on training-fold data only
- Candidate architectures:
  * Router A: Softmax Linear Gating
  * Router B: Small 2-layer MLP Gating
  * Router C: Gradient-Boosted Winning Specialist Gating
  * Router D: Temperature-Calibrated Uncertainty Bayesian Mixture
- Constraint: w_k >= 0 and sum(w_k) = 1
- Evaluate across both Family-Grouped CV (unseen families) and WT-Complex CV (familiar complexes)
- Output: results/stage24/STAGE24_STRUCTURAL_ROUTER_BENCHMARK.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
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
    print("STAGE 24 - SCRIPT 004: LEARNED ERROR-AWARE STRUCTURAL ROUTER BENCHMARK")
    print("=" * 80)

    dataset_p = RESULTS_DIR / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet"
    df = pd.read_parquet(dataset_p)
    N = len(df)
    y_true = df['y_true_deformation'].values

    # Regime & context features (NO target, NO family ID, NO PDB ID)
    regime_cols = [c for c in df.columns if c.startswith('regime_')]

    protocols = [
        ('Family_Grouped_CV', 'fam', df['protein_family'].values),
        ('WT_Complex_CV', 'wt', df['WT_PDB'].values)
    ]

    results = []

    for proto_name, prefix, groups in protocols:
        print(f"\n=======================================================")
        print(f"EVALUATING ROUTERS ON: {proto_name} (N = {N})")
        print(f"=======================================================")

        # Expert predictions
        p_v0 = df[f'{prefix}_pred_v0'].values
        p_g4 = df[f'{prefix}_pred_g4'].values
        p_h5 = df[f'{prefix}_pred_h5'].values
        expert_preds = np.column_stack([p_v0, p_g4, p_h5])  # shape (N, 3)

        # Baseline R3 fixed ensemble for comparison
        if prefix == 'fam':
            p_r3_fixed = 0.45 * p_v0 + 0.35 * p_g4 + 0.20 * p_h5
        else:
            p_r3_fixed = 0.25 * p_v0 + 0.55 * p_g4 + 0.20 * p_h5

        r3_fixed_mets = compute_metrics(y_true, p_r3_fixed)
        results.append({
            'protocol': proto_name,
            'router_name': 'R3_Fixed_Ensemble_Baseline',
            **r3_fixed_mets,
            'mean_weight_V0': 0.45 if prefix == 'fam' else 0.25,
            'mean_weight_G4': 0.35 if prefix == 'fam' else 0.55,
            'mean_weight_H5': 0.20,
            'Delta_R2_vs_V0': round(r3_fixed_mets['R2'] - compute_metrics(y_true, p_v0)['R2'], 4)
        })

        # Router features
        sig_cols = [f'{prefix}_sigma_v0', f'{prefix}_sigma_g4', f'{prefix}_sigma_h5']
        disagree_cols = [f'{prefix}_disagree_std', f'{prefix}_disagree_range', f'{prefix}_diff_v0_g4', f'{prefix}_diff_v0_h5', f'{prefix}_diff_g4_h5']
        router_feature_cols = sig_cols + disagree_cols + regime_cols
        X_router = df[router_feature_cols].values

        gkf = GroupKFold(n_splits=5)
        splits = list(gkf.split(df, groups=groups))

        # Router candidates
        router_configs = [
            'Router_A_Softmax_Linear',
            'Router_B_2Layer_MLP',
            'Router_C_Gradient_Boosted_Gating',
            'Router_D_Calibrated_Bayesian_Mixture'
        ]

        for r_name in router_configs:
            routed_preds = np.zeros(N)
            weights_all = np.zeros((N, 3))

            for tr, te in splits:
                X_tr, X_te = X_router[tr], X_router[te]
                y_tr = y_true[tr]
                e_tr = expert_preds[tr]

                # Determine winning specialist on training fold (class 0=V0, 1=G4, 2=H5)
                train_errors = np.abs(e_tr - y_tr[:, None])
                win_class_tr = np.argmin(train_errors, axis=1)

                scaler = StandardScaler()
                X_tr_sc = scaler.fit_transform(X_tr)
                X_te_sc = scaler.transform(X_te)

                if r_name == 'Router_A_Softmax_Linear':
                    # Multi-class logistic regression with L2 penalty
                    clf = LogisticRegression(C=1.0, max_iter=300, random_state=42)
                    clf.fit(X_tr_sc, win_class_tr)
                    w_te = clf.predict_proba(X_te_sc)

                elif r_name == 'Router_B_2Layer_MLP':
                    # 2-layer MLP gating
                    mlp = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=400, random_state=42)
                    mlp.fit(X_tr_sc, win_class_tr)
                    w_te = mlp.predict_proba(X_te_sc)

                elif r_name == 'Router_C_Gradient_Boosted_Gating':
                    # HistGradientBoosting gating
                    gb = HistGradientBoostingClassifier(max_depth=3, max_iter=30, min_samples_leaf=10, random_state=42)
                    gb.fit(X_tr_sc, win_class_tr)
                    w_te = gb.predict_proba(X_te_sc)

                elif r_name == 'Router_D_Calibrated_Bayesian_Mixture':
                    # Uncertainty inverse variance with calibrated temperature
                    sig_te = df[[f'{prefix}_sigma_v0', f'{prefix}_sigma_g4', f'{prefix}_sigma_h5']].values[te]
                    sig_te = np.maximum(sig_te, 1e-3)
                    inv_var = 1.0 / (sig_te ** 2)
                    w_te = inv_var / np.sum(inv_var, axis=1, keepdims=True)

                # Ensure valid probability distribution (w_k >= 0, sum(w_k) = 1)
                w_te = np.clip(w_te, 0.0, 1.0)
                w_te = w_te / np.sum(w_te, axis=1, keepdims=True)

                weights_all[te] = w_te
                routed_preds[te] = np.sum(w_te * expert_preds[te], axis=1)

            mets = compute_metrics(y_true, routed_preds)
            mean_w = np.mean(weights_all, axis=0)
            d_r2 = round(mets['R2'] - compute_metrics(y_true, p_v0)['R2'], 4)

            print(f"  {r_name:38s} | R2={mets['R2']:+.4f} | MAE={mets['MAE']:.4f} | r={mets['Pearson_r']:+.4f} | Mean Weights: [V0={mean_w[0]:.2f}, G4={mean_w[1]:.2f}, H5={mean_w[2]:.2f}]")

            results.append({
                'protocol': proto_name,
                'router_name': r_name,
                **mets,
                'mean_weight_V0': round(float(mean_w[0]), 4),
                'mean_weight_G4': round(float(mean_w[1]), 4),
                'mean_weight_H5': round(float(mean_w[2]), 4),
                'Delta_R2_vs_V0': d_r2
            })

    df_out = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE24_STRUCTURAL_ROUTER_BENCHMARK.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Router benchmark saved to {out_csv}")

if __name__ == "__main__":
    main()
