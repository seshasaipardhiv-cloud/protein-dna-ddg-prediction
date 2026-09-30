"""
Stage 4 - Step 6: Strict Nested Validation for Ensemble Stacking
===============================================================
Outer Split: 5-Fold PDB GroupKFold
Inner Split: 5-Fold PDB GroupKFold within outer-training partition
Ensemble Schemes:
1. Equal Averaging (pre-registered baseline)
2. Non-Negative Least Squares (NNLS, constrained w_i >= 0, sum w_i = 1)
3. Ridge Stacking (alpha tuned on inner CV)

Generates honest, leak-free outer OOF ensemble predictions.
Saves:
- results/stage4/nested_ensemble_validation.csv
- results/stage4/oof_ensemble_weights.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from scipy.optimize import nnls
from xgboost import XGBRegressor
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage2.train_models import compute_metrics
import importlib
cand_mod = importlib.import_module("scripts.stage4.05_train_candidate_models_oof")
build_mutation_invariant_features = cand_mod.build_mutation_invariant_features
SmallMLP = cand_mod.SmallMLP
train_mlp_fold = cand_mod.train_mlp_fold


def fit_nnls_weights(X_preds, y_true):
    """Fit normalized Non-Negative Least Squares weights."""
    w, _ = nnls(X_preds, y_true)
    if np.sum(w) > 0:
        w = w / np.sum(w)
    else:
        w = np.ones(X_preds.shape[1]) / X_preds.shape[1]
    return w

def main():
    print("=" * 75)
    print("STAGE 4 - STEP 6: STRICT NESTED ENSEMBLE VALIDATION (LEAKAGE-FREE)")
    print("=" * 75)

    df_tr = pd.read_csv("data/expanded/expanded_train_pool.csv")
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")

    X_esm = tr_feats['esm_feats']
    X_phys = tr_feats['phys_feats']
    y = tr_feats['y']
    pdb_ids = df_tr['pdb_id'].values

    # Feature sets
    X_c1 = X_phys.copy()
    X_c2 = np.hstack([X_esm, X_phys])
    X_c3 = X_c2.copy()
    X_inv = build_mutation_invariant_features(df_tr)
    X_c4 = np.hstack([X_inv, X_esm[:, 640:1280]])

    outer_gkf = GroupKFold(n_splits=5)
    groups = pdb_ids

    # Outer OOF prediction arrays
    outer_pred_equal = np.zeros(len(y))
    outer_pred_nnls = np.zeros(len(y))
    outer_pred_ridge = np.zeros(len(y))

    outer_weights_nnls = []
    outer_weights_ridge = []

    print("Running 5-fold Nested PDB GroupKFold...")
    for outer_fold, (out_tr_idx, out_val_idx) in enumerate(outer_gkf.split(X_phys, y, groups)):
        print(f"\n>>> Outer Fold {outer_fold + 1}/5 (Train: {len(out_tr_idx)}, Test: {len(out_val_idx)})")
        
        # Inner loop on out_tr_idx
        y_inner = y[out_tr_idx]
        groups_inner = groups[out_tr_idx]
        inner_gkf = GroupKFold(n_splits=5)

        inner_oof_c1 = np.zeros(len(y_inner))
        inner_oof_c2 = np.zeros(len(y_inner))
        inner_oof_c3 = np.zeros(len(y_inner))
        inner_oof_c4 = np.zeros(len(y_inner))

        for in_fold, (in_tr_idx, in_val_idx) in enumerate(inner_gkf.split(X_c1[out_tr_idx], y_inner, groups_inner)):
            # C1
            sc_c1 = StandardScaler().fit(X_c1[out_tr_idx][in_tr_idx])
            m_c1 = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.8, random_state=100+in_fold)
            m_c1.fit(sc_c1.transform(X_c1[out_tr_idx][in_tr_idx]), y_inner[in_tr_idx])
            inner_oof_c1[in_val_idx] = m_c1.predict(sc_c1.transform(X_c1[out_tr_idx][in_val_idx]))

            # C2
            sc_c2 = StandardScaler().fit(X_c2[out_tr_idx][in_tr_idx])
            m_c2 = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.8, random_state=100+in_fold)
            m_c2.fit(sc_c2.transform(X_c2[out_tr_idx][in_tr_idx]), y_inner[in_tr_idx])
            inner_oof_c2[in_val_idx] = m_c2.predict(sc_c2.transform(X_c2[out_tr_idx][in_val_idx]))

            # C3
            sc_c3 = StandardScaler().fit(X_c3[out_tr_idx][in_tr_idx])
            _, val_p_c3 = train_mlp_fold(
                sc_c3.transform(X_c3[out_tr_idx][in_tr_idx]), y_inner[in_tr_idx],
                sc_c3.transform(X_c3[out_tr_idx][in_val_idx]), y_inner[in_val_idx],
                in_dim=X_c3.shape[1], epochs=30, seed=100+in_fold
            )
            inner_oof_c3[in_val_idx] = val_p_c3

            # C4
            sc_c4 = StandardScaler().fit(X_c4[out_tr_idx][in_tr_idx])
            m_c4 = XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.8, random_state=100+in_fold)
            m_c4.fit(sc_c4.transform(X_c4[out_tr_idx][in_tr_idx]), y_inner[in_tr_idx])
            inner_oof_c4[in_val_idx] = m_c4.predict(sc_c4.transform(X_c4[out_tr_idx][in_val_idx]))

        # Stack inner OOF predictions: (N_inner, 4)
        X_inner_preds = np.column_stack([inner_oof_c1, inner_oof_c2, inner_oof_c3, inner_oof_c4])

        # 1. Fit NNLS on inner predictions
        w_nnls = fit_nnls_weights(X_inner_preds, y_inner)
        outer_weights_nnls.append(w_nnls.tolist())

        # 2. Fit RidgeCV on inner predictions
        ridge_meta = RidgeCV(alphas=np.logspace(-2, 3, 20), fit_intercept=True)
        ridge_meta.fit(X_inner_preds, y_inner)
        outer_weights_ridge.append(ridge_meta.coef_.tolist())

        print(f"  Inner fitted NNLS weights: C1={w_nnls[0]:.3f}, C2={w_nnls[1]:.3f}, C3={w_nnls[2]:.3f}, C4={w_nnls[3]:.3f}")
        print(f"  Inner fitted Ridge alpha: {ridge_meta.alpha_:.4f}, coefs: {np.round(ridge_meta.coef_, 3)}")

        # Fit outer base models on full outer_train
        sc_c1_out = StandardScaler().fit(X_c1[out_tr_idx])
        m1_out = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42)
        m1_out.fit(sc_c1_out.transform(X_c1[out_tr_idx]), y_inner)
        test_p1 = m1_out.predict(sc_c1_out.transform(X_c1[out_val_idx]))

        sc_c2_out = StandardScaler().fit(X_c2[out_tr_idx])
        m2_out = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42)
        m2_out.fit(sc_c2_out.transform(X_c2[out_tr_idx]), y_inner)
        test_p2 = m2_out.predict(sc_c2_out.transform(X_c2[out_val_idx]))

        sc_c3_out = StandardScaler().fit(X_c3[out_tr_idx])
        _, test_p3 = train_mlp_fold(
            sc_c3_out.transform(X_c3[out_tr_idx]), y_inner,
            sc_c3_out.transform(X_c3[out_val_idx]), y[out_val_idx],
            in_dim=X_c3.shape[1], epochs=35, seed=42
        )

        sc_c4_out = StandardScaler().fit(X_c4[out_tr_idx])
        m4_out = XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42)
        m4_out.fit(sc_c4_out.transform(X_c4[out_tr_idx]), y_inner)
        test_p4 = m4_out.predict(sc_c4_out.transform(X_c4[out_val_idx]))

        X_outer_test_preds = np.column_stack([test_p1, test_p2, test_p3, test_p4])

        # Generate outer OOF ensemble predictions
        outer_pred_equal[out_val_idx] = np.mean(X_outer_test_preds, axis=1)
        outer_pred_nnls[out_val_idx] = np.dot(X_outer_test_preds, w_nnls)
        outer_pred_ridge[out_val_idx] = ridge_meta.predict(X_outer_test_preds)

    # ------------------------------------------------------------------
    # Global Fit of Ensemble Weights on all 1,180 Step 5 OOF Predictions
    # ------------------------------------------------------------------
    df_step5_oof = pd.read_csv("results/stage4/candidate_oof_predictions.csv")
    X_all_oof = df_step5_oof[['pred_C1', 'pred_C2', 'pred_C3', 'pred_C4']].values
    y_all = df_step5_oof['y_true'].values

    final_w_nnls = fit_nnls_weights(X_all_oof, y_all)
    final_ridge = RidgeCV(alphas=np.logspace(-2, 3, 20), fit_intercept=True)
    final_ridge.fit(X_all_oof, y_all)

    global_weights = {
        "description": "Ensemble weights fitted strictly on internal training OOF predictions without benchmark labels",
        "members": ["C1_Physics_XGB", "C2_ESM_Phys_XGB", "C3_ESM_Phys_MLP", "C4_Invariant_ESM_XGB"],
        "equal_weights": [0.25, 0.25, 0.25, 0.25],
        "nnls_weights": {
            "C1_Physics_XGB": round(float(final_w_nnls[0]), 4),
            "C2_ESM_Phys_XGB": round(float(final_w_nnls[1]), 4),
            "C3_ESM_Phys_MLP": round(float(final_w_nnls[2]), 4),
            "C4_Invariant_ESM_XGB": round(float(final_w_nnls[3]), 4)
        },
        "ridge_weights": {
            "alpha": round(float(final_ridge.alpha_), 4),
            "intercept": round(float(final_ridge.intercept_), 4),
            "coefficients": {
                "C1_Physics_XGB": round(float(final_ridge.coef_[0]), 4),
                "C2_ESM_Phys_XGB": round(float(final_ridge.coef_[1]), 4),
                "C3_ESM_Phys_MLP": round(float(final_ridge.coef_[2]), 4),
                "C4_Invariant_ESM_XGB": round(float(final_ridge.coef_[3]), 4)
            }
        },
        "nested_cv_average_weights": {
            "nnls_mean": np.mean(outer_weights_nnls, axis=0).round(4).tolist(),
            "ridge_coef_mean": np.mean(outer_weights_ridge, axis=0).round(4).tolist()
        }
    }

    out_weights_json = "results/stage4/oof_ensemble_weights.json"
    with open(out_weights_json, 'w', encoding='utf-8') as f:
        json.dump(global_weights, f, indent=2)
    print(f"\n[SAVED] Global ensemble weights saved to: {out_weights_json}")

    # ------------------------------------------------------------------
    # Compute and Save Honest Outer OOF Scorecard
    # ------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("HONEST NESTED ENSEMBLE VALIDATION SCORECARD (OUTER OOF):")
    print("=" * 75)

    ensemble_schemes = {
        "Best Single Base Model (C2)": df_step5_oof['pred_C2'].values,
        "Ensemble: Equal Weighting (C1+C2+C3+C4)": outer_pred_equal,
        "Ensemble: Nested NNLS Stacking": outer_pred_nnls,
        "Ensemble: Nested Ridge Stacking": outer_pred_ridge
    }

    res_rows = []
    for name, p in ensemble_schemes.items():
        m = compute_metrics(y, p)
        res_rows.append({
            "Model_or_Ensemble": name,
            "Outer_OOF_Pearson_r": round(m['Pearson_r'], 4),
            "Outer_OOF_Spearman_rho": round(m['Spearman_rho'], 4),
            "Outer_OOF_R2": round(m['R2'], 4),
            "Outer_OOF_MAE": round(m['MAE'], 4),
            "Outer_OOF_RMSE": round(m['RMSE'], 4)
        })
        print(f"{name:45s} | r = {m['Pearson_r']:.4f} | R² = {m['R2']:.4f} | MAE = {m['MAE']:.4f}")

    df_res = pd.DataFrame(res_rows)
    out_csv = "results/stage4/nested_ensemble_validation.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nSaved nested ensemble scorecard to: {out_csv}")

if __name__ == "__main__":
    main()
