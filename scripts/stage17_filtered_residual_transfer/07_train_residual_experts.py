"""
Stage 17 - Step 07: Train Residual Experts & Specialist Residual Heads
=====================================================================
Per Stage 17 Requirements 9, 10, & 14:
  Trains models to learn: residual = y_true - stage14_oof_prediction.
  
  Architectures Evaluated under 5-Fold PDB GroupKFold:
    A. Linear Residual Model
    B. Ridge Residual Model
    C. ElasticNet Residual Model
    D. LightGBM Residual Model
    E. XGBoost Residual Model
    F. Random Forest Residual Model
    G. Shallow MLP Residual Model
    H. Direction + Magnitude Decomposition Model
    I. Specialist Residual Heads (Protein, DNA, Joint, Interface, Structural, Transfer)
       with Simplex Constrained Gating Mixture

Outputs:
  models/stage17/stage17_residual_models.pkl
  results/stage17/residual_models_cv_results.csv
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV, ElasticNetCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import lightgbm as lgb
import xgboost as xgb
from scipy.optimize import minimize

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def train_and_eval_residual_model(model_cls, kwargs, X_tr, y_res, folds, X_bm=None):
    """5-Fold GroupKFold OOF generation and benchmark inference."""
    oof_preds = np.zeros(len(y_res), dtype=np.float32)
    bm_preds_list = []

    for f in range(5):
        val_mask = (folds == f)
        train_mask = ~val_mask

        mod = model_cls(**kwargs)
        mod.fit(X_tr[train_mask], y_res[train_mask])
        oof_preds[val_mask] = mod.predict(X_tr[val_mask])

        if X_bm is not None:
            bm_preds_list.append(mod.predict(X_bm))

    bm_pred = np.mean(bm_preds_list, axis=0) if X_bm is not None else None
    return oof_preds, bm_pred


def main():
    print("=" * 80)
    print("STAGE 17 - STEP 07: TRAIN RESIDUAL EXPERTS & SPECIALIST HEADS")
    print("=" * 80)

    # 1. Load data
    train_data = np.load("data/stage17/residual_features_train.npz")
    bench_data = np.load("data/stage17/residual_features_bench.npz")

    X_res_tr = train_data['X_res']          # (850, 240)
    X_res_bm = bench_data['X_res']          # (976, 240)
    X_ctrl_tr = train_data['X_ctrl']        # (850, 240)
    X_ctrl_bm = bench_data['X_ctrl']        # (976, 240)

    y_res = train_data['y_res']              # residual = y - y_s14
    y_abs = train_data['y_abs']              # |residual|
    y_dir = train_data['y_dir']              # binary direction (residual >= 0)
    y_true = train_data['y_true']
    y_s14_oof = train_data['y_s14']
    folds = train_data['folds']
    is_prot = train_data['is_prot']

    # Standardize features for linear/MLP models
    mean_X = np.mean(X_res_tr, axis=0)
    std_X = np.std(X_res_tr, axis=0) + 1e-6
    X_norm_tr = (X_res_tr - mean_X) / std_X
    X_norm_bm = (X_res_bm - mean_X) / std_X

    # 2. Evaluate Candidate Residual Architectures
    models_dict = {}
    cv_records = []

    print("\n--- Training Candidate Residual Models ---")

    # A. Linear Model
    print("Evaluating Linear Residual Model...")
    oof_lin, bm_lin = train_and_eval_residual_model(LinearRegression, {}, X_norm_tr, y_res, folds, X_norm_bm)
    m_lin = compute_metrics(y_res, oof_lin)
    cv_records.append({"model": "Linear", "res_r": m_lin['r'], "res_MAE": m_lin['mae'], "res_RMSE": m_lin['rmse']})

    # B. Ridge Model
    print("Evaluating Ridge Residual Model...")
    oof_ridge, bm_ridge = train_and_eval_residual_model(RidgeCV, {"alphas": np.logspace(-2, 4, 30)}, X_norm_tr, y_res, folds, X_norm_bm)
    m_ridge = compute_metrics(y_res, oof_ridge)
    cv_records.append({"model": "Ridge", "res_r": m_ridge['r'], "res_MAE": m_ridge['mae'], "res_RMSE": m_ridge['rmse']})

    # C. ElasticNet Model
    print("Evaluating ElasticNet Residual Model...")
    oof_enet, bm_enet = train_and_eval_residual_model(ElasticNetCV, {"l1_ratio": [0.1, 0.5, 0.9], "random_state": 42}, X_norm_tr, y_res, folds, X_norm_bm)
    m_enet = compute_metrics(y_res, oof_enet)
    cv_records.append({"model": "ElasticNet", "res_r": m_enet['r'], "res_MAE": m_enet['mae'], "res_RMSE": m_enet['rmse']})

    # D. LightGBM Residual Model
    print("Evaluating LightGBM Residual Model...")
    lgb_params = {
        "n_estimators": 100,
        "learning_rate": 0.02,
        "max_depth": 3,
        "colsample_bytree": 0.7,
        "subsample": 0.8,
        "min_child_samples": 15,
        "random_state": 42,
        "verbose": -1
    }
    oof_lgb, bm_lgb = train_and_eval_residual_model(lgb.LGBMRegressor, lgb_params, X_res_tr, y_res, folds, X_res_bm)
    m_lgb = compute_metrics(y_res, oof_lgb)
    cv_records.append({"model": "LightGBM", "res_r": m_lgb['r'], "res_MAE": m_lgb['mae'], "res_RMSE": m_lgb['rmse']})

    # E. XGBoost Residual Model
    print("Evaluating XGBoost Residual Model...")
    xgb_params = {
        "n_estimators": 100,
        "learning_rate": 0.02,
        "max_depth": 3,
        "colsample_bytree": 0.7,
        "subsample": 0.8,
        "random_state": 42,
        "verbosity": 0
    }
    oof_xgb, bm_xgb = train_and_eval_residual_model(xgb.XGBRegressor, xgb_params, X_res_tr, y_res, folds, X_res_bm)
    m_xgb = compute_metrics(y_res, oof_xgb)
    cv_records.append({"model": "XGBoost", "res_r": m_xgb['r'], "res_MAE": m_xgb['mae'], "res_RMSE": m_xgb['rmse']})

    # F. Random Forest Residual Model
    print("Evaluating Random Forest Residual Model...")
    rf_params = {"n_estimators": 100, "max_depth": 5, "min_samples_leaf": 5, "random_state": 42, "n_jobs": -1}
    oof_rf, bm_rf = train_and_eval_residual_model(RandomForestRegressor, rf_params, X_res_tr, y_res, folds, X_res_bm)
    m_rf = compute_metrics(y_res, oof_rf)
    cv_records.append({"model": "RandomForest", "res_r": m_rf['r'], "res_MAE": m_rf['mae'], "res_RMSE": m_rf['rmse']})

    # G. Shallow MLP Residual Model
    print("Evaluating Shallow MLP Residual Model...")
    mlp_params = {"hidden_layer_sizes": (64, 32), "alpha": 1e-2, "max_iter": 150, "random_state": 42, "early_stopping": True}
    oof_mlp, bm_mlp = train_and_eval_residual_model(MLPRegressor, mlp_params, X_norm_tr, y_res, folds, X_norm_bm)
    m_mlp = compute_metrics(y_res, oof_mlp)
    cv_records.append({"model": "ShallowMLP", "res_r": m_mlp['r'], "res_MAE": m_mlp['mae'], "res_RMSE": m_mlp['rmse']})

    # H. Direction + Magnitude Residual Decomposition
    print("Evaluating Direction + Magnitude Decomposition Model...")
    oof_dir = np.zeros(len(y_res), dtype=np.float32)
    oof_mag = np.zeros(len(y_res), dtype=np.float32)
    bm_dir_list, bm_mag_list = [], []

    for f in range(5):
        val_mask = (folds == f)
        tr_mask = ~val_mask

        # Direction classifier (predict probability of positive residual)
        clf_dir = lgb.LGBMClassifier(n_estimators=80, learning_rate=0.03, max_depth=3, random_state=42, verbose=-1)
        clf_dir.fit(X_res_tr[tr_mask], y_dir[tr_mask])
        p_dir = clf_dir.predict_proba(X_res_tr[val_mask])[:, 1]
        # Map probability [0, 1] to expected sign [-1, +1]
        oof_dir[val_mask] = 2.0 * p_dir - 1.0
        bm_dir_list.append(2.0 * clf_dir.predict_proba(X_res_bm)[:, 1] - 1.0)

        # Magnitude regressor (predict |residual|)
        reg_mag = lgb.LGBMRegressor(n_estimators=80, learning_rate=0.03, max_depth=3, random_state=42, verbose=-1)
        reg_mag.fit(X_res_tr[tr_mask], y_abs[tr_mask])
        oof_mag[val_mask] = reg_mag.predict(X_res_tr[val_mask])
        bm_mag_list.append(reg_mag.predict(X_res_bm))

    oof_decomp = oof_dir * oof_mag
    bm_decomp = np.mean(bm_dir_list, axis=0) * np.mean(bm_mag_list, axis=0)
    m_decomp = compute_metrics(y_res, oof_decomp)
    cv_records.append({"model": "DirMagDecomp", "res_r": m_decomp['r'], "res_MAE": m_decomp['mae'], "res_RMSE": m_decomp['rmse']})

    # I. Control Full Pool Residual (Identical LightGBM architecture on Control features)
    print("Evaluating Control Full Pool Residual Model...")
    oof_ctrl, bm_ctrl = train_and_eval_residual_model(lgb.LGBMRegressor, lgb_params, X_ctrl_tr, y_res, folds, X_ctrl_bm)
    m_ctrl = compute_metrics(y_res, oof_ctrl)
    cv_records.append({"model": "ControlFullPool", "res_r": m_ctrl['r'], "res_MAE": m_ctrl['mae'], "res_RMSE": m_ctrl['rmse']})

    # 3. Specialist Residual Heads
    print("\n--- Training Specialist Residual Heads ---")
    # Subsets of features:
    # 1. Protein Head: uses protein embeddings (cols 0:64) + protein-specific novelty
    # 2. DNA Head: uses DNA embeddings (cols 64:128) + DNA-specific novelty
    # 3. Joint Head: uses Joint embeddings (cols 128:224)
    # 4. Interface Head: uses interface novelty (cols 224:232)
    # 5. Structural Head: uses RMSD & B-factors (cols 227:232)
    # 6. Pure Transfer Head: uses pure 224-dim transferred representations (cols 0:224)

    oof_head_prot, bm_head_prot = train_and_eval_residual_model(lgb.LGBMRegressor, lgb_params, X_res_tr[:, 0:64], y_res, folds, X_res_bm[:, 0:64])
    oof_head_dna, bm_head_dna = train_and_eval_residual_model(lgb.LGBMRegressor, lgb_params, X_res_tr[:, 64:128], y_res, folds, X_res_bm[:, 64:128])
    oof_head_joint, bm_head_joint = train_and_eval_residual_model(lgb.LGBMRegressor, lgb_params, X_res_tr[:, 128:224], y_res, folds, X_res_bm[:, 128:224])
    oof_head_inter, bm_head_inter = train_and_eval_residual_model(lgb.LGBMRegressor, lgb_params, X_res_tr[:, 224:232], y_res, folds, X_res_bm[:, 224:232])
    oof_head_struct, bm_head_struct = train_and_eval_residual_model(lgb.LGBMRegressor, lgb_params, X_res_tr[:, 227:235], y_res, folds, X_res_bm[:, 227:235])
    oof_head_trans, bm_head_trans = train_and_eval_residual_model(lgb.LGBMRegressor, lgb_params, X_res_tr[:, 0:224], y_res, folds, X_res_bm[:, 0:224])

    specialist_oof_matrix = np.column_stack([
        oof_head_prot, oof_head_dna, oof_head_joint, oof_head_inter, oof_head_struct, oof_head_trans
    ])
    specialist_bm_matrix = np.column_stack([
        bm_head_prot, bm_head_dna, bm_head_joint, bm_head_inter, bm_head_struct, bm_head_trans
    ])

    # Constrained Simplex Gating Mixture: min || y_res - S * w ||^2  s.t. w >= 0, sum(w) = 1
    def objective_simplex(w):
        pred = specialist_oof_matrix @ w
        return np.mean((y_res - pred) ** 2)

    init_w = np.ones(6) / 6.0
    bounds = [(0.0, 1.0) for _ in range(6)]
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    res_opt = minimize(objective_simplex, init_w, bounds=bounds, constraints=constraints)
    simplex_weights = res_opt.x
    print(f"Optimal Simplex Gating Mixture Weights: {np.round(simplex_weights, 3)}")

    oof_specialists = specialist_oof_matrix @ simplex_weights
    bm_specialists = specialist_bm_matrix @ simplex_weights
    m_spec = compute_metrics(y_res, oof_specialists)
    cv_records.append({"model": "SpecialistsMixture", "res_r": m_spec['r'], "res_MAE": m_spec['mae'], "res_RMSE": m_spec['rmse']})

    # Summary DataFrame
    df_cv = pd.DataFrame(cv_records)
    df_cv.to_csv("results/stage17/residual_models_cv_results.csv", index=False)
    print("\nResidual Models Comparative CV Results:")
    print(df_cv.to_string(index=False))

    # Save all OOF and Benchmark predictions for downstream steps
    models_dict = {
        "oof_linear": oof_lin, "bm_linear": bm_lin,
        "oof_ridge": oof_ridge, "bm_ridge": bm_ridge,
        "oof_enet": oof_enet, "bm_enet": bm_enet,
        "oof_lgb": oof_lgb, "bm_lgb": bm_lgb,
        "oof_xgb": oof_xgb, "bm_xgb": bm_xgb,
        "oof_rf": oof_rf, "bm_rf": bm_rf,
        "oof_mlp": oof_mlp, "bm_mlp": bm_mlp,
        "oof_decomp": oof_decomp, "bm_decomp": bm_decomp,
        "oof_ctrl": oof_ctrl, "bm_ctrl": bm_ctrl,
        "oof_head_prot": oof_head_prot, "bm_head_prot": bm_head_prot,
        "oof_head_dna": oof_head_dna, "bm_head_dna": bm_head_dna,
        "oof_head_joint": oof_head_joint, "bm_head_joint": bm_head_joint,
        "oof_head_inter": oof_head_inter, "bm_head_inter": bm_head_inter,
        "oof_head_struct": oof_head_struct, "bm_head_struct": bm_head_struct,
        "oof_head_trans": oof_head_trans, "bm_head_trans": bm_head_trans,
        "oof_specialists": oof_specialists, "bm_specialists": bm_specialists,
        "simplex_weights": simplex_weights
    }

    out_pkl = "models/stage17/stage17_residual_models.pkl"
    with open(out_pkl, 'wb') as f:
        pickle.dump(models_dict, f)

    print(f"\nSaved all residual models & predictions to: {out_pkl}")
    print("=" * 80)


if __name__ == '__main__':
    main()
