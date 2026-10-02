"""
Stage 94 - Script 05: Mechanism-Conditioned Amplitude Models (Candidates A, B, C, D, E)
Author: Antigravity AI
Date: October 2026

Evaluates 5 candidate amplitude architectures under strict 5-Fold GroupKFold:
- Model A: Ridge Amplitude Regressor
- Model B: ElasticNet Amplitude Regressor
- Model C: Conservative HistGradientBoosting Regressor
- Model D: Low-Rank Mechanism x Context Factorization Regressor
- Model E: Two-Stage Model (Sign x Conditional Magnitude)

Outputs:
results/stage94/STAGE94_MODEL_COMPARISON.csv
results/stage94/stage94_amplitude_oof.parquet
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def main():
    print("=" * 80)
    print("STAGE 94 - STEP 05: MECHANISM-CONDITIONED AMPLITUDE MODELS (A, B, C, D, E)")
    print("=" * 80)
    
    feat_path = "results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet"
    sign_path = "results/stage94/stage94_sign_oof.parquet"
    fold_path = "results/stage94/stage94_cv_folds.csv"
    
    df = pd.read_parquet(feat_path)
    df_sign = pd.read_parquet(sign_path)
    df_folds = pd.read_csv(fold_path)
    
    df["cv_fold"] = df_folds["cv_fold"].values
    
    y_true = df["y_true"].values
    y_s76 = df["y_stage76"].values
    target_res = y_true - y_s76
    target_mag = np.abs(target_res)
    
    # Select feature columns (numerical mechanism & normalized features)
    exclude_cols = [
        "mutation_identifier", "canon_key", "complex_id", "pdb_id", "chain_id", "position",
        "wild_type", "mutant", "y_true", "y_stage76", "residual_s76", "cv_fold"
    ]
    feature_cols = [c for c in df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]
    print(f"Using {len(feature_cols)} mechanism & amplitude features.")
    
    # Storage for OOF predictions
    oof_c_A = np.zeros(len(df))
    oof_c_B = np.zeros(len(df))
    oof_c_C = np.zeros(len(df))
    oof_c_D = np.zeros(len(df))
    oof_c_E = np.zeros(len(df))
    oof_mag_E = np.zeros(len(df))
    
    for f in range(5):
        train_idx = np.where(df["cv_fold"] != f)[0]
        val_idx = np.where(df["cv_fold"] == f)[0]
        
        X_train = df.iloc[train_idx][feature_cols].values
        y_train_res = target_res[train_idx]
        y_train_mag = target_mag[train_idx]
        
        X_val = df.iloc[val_idx][feature_cols].values
        
        # 1. Model A: Ridge Amplitude Regressor
        pipe_A = Pipeline([
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=150.0, random_state=42 + f))
        ])
        pipe_A.fit(X_train, y_train_res)
        oof_c_A[val_idx] = pipe_A.predict(X_val)
        
        # 2. Model B: ElasticNet Amplitude Regressor
        pipe_B = Pipeline([
            ("scaler", StandardScaler()),
            ("reg", ElasticNet(alpha=0.15, l1_ratio=0.1, random_state=42 + f, max_iter=2000))
        ])
        pipe_B.fit(X_train, y_train_res)
        oof_c_B[val_idx] = pipe_B.predict(X_val)
        
        # 3. Model C: Conservative HistGradientBoosting Regressor
        hgb_C = HistGradientBoostingRegressor(
            max_depth=2,
            min_samples_leaf=40,
            l2_regularization=12.0,
            learning_rate=0.03,
            max_iter=60,
            random_state=42 + f
        )
        hgb_C.fit(X_train, y_train_res)
        oof_c_C[val_idx] = hgb_C.predict(X_val)
        
        # 4. Model D: Low-Rank Mechanism x Context Model (TruncatedSVD + Ridge)
        pipe_D = Pipeline([
            ("scaler", StandardScaler()),
            ("svd", TruncatedSVD(n_components=12, random_state=42 + f)),
            ("reg", Ridge(alpha=50.0, random_state=42 + f))
        ])
        pipe_D.fit(X_train, y_train_res)
        oof_c_D[val_idx] = pipe_D.predict(X_val)
        
        # 5. Model E: Two-Stage Model (Sign x Magnitude)
        # Magnitude model fits |e| on training fold
        hgb_E_mag = HistGradientBoostingRegressor(
            max_depth=2,
            min_samples_leaf=40,
            l2_regularization=10.0,
            learning_rate=0.03,
            max_iter=50,
            random_state=42 + f
        )
        hgb_E_mag.fit(X_train, y_train_mag)
        pred_mag = hgb_E_mag.predict(X_val)
        oof_mag_E[val_idx] = pred_mag
        
        # Multiply predicted magnitude by signed direction from script 04
        signed_dir = df_sign.iloc[val_idx]["signed_direction_hgb"].values
        oof_c_E[val_idx] = signed_dir * pred_mag * 0.35 # damped transport factor
        
    # Baseline Metrics
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    s76_sse = np.sum((y_true - y_s76) ** 2)
    s76_r2 = 1.0 - s76_sse / sst
    s76_rmse = np.sqrt(np.mean((y_true - y_s76) ** 2))
    s76_mae = np.mean(np.abs(y_true - y_s76))
    s76_r = np.corrcoef(y_true, y_s76)[0, 1]
    
    models = [
        ("Stage 76 Baseline", np.zeros(len(df)), "Frozen Prior"),
        ("Model_A_Ridge", oof_c_A, "Ridge Linear Amplitude"),
        ("Model_B_ElasticNet", oof_c_B, "ElasticNet Sparse Amplitude"),
        ("Model_C_HGB", oof_c_C, "Conservative HistGradientBoosting"),
        ("Model_D_LowRank", oof_c_D, "Low-Rank SVD (12 comp) + Ridge"),
        ("Model_E_TwoStage", oof_c_E, "Two-Stage Sign x Magnitude")
    ]
    
    comp_rows = []
    for name, c_pred, arch in models:
        y_pred = y_s76 + c_pred
        err = y_true - y_pred
        sse = float(np.sum(err ** 2))
        r2 = float(1.0 - sse / sst)
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        r = float(np.corrcoef(y_true, y_pred)[0, 1])
        d_sse = sse - s76_sse
        d_r2 = r2 - s76_r2
        
        comp_rows.append({
            "Model": name,
            "Architecture": arch,
            "SSE": round(sse, 4),
            "R2": round(r2, 6),
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "Pearson_r": round(r, 4),
            "Delta_SSE": round(d_sse, 4),
            "Delta_R2": round(d_r2, 6)
        })
        
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv("results/stage94/STAGE94_MODEL_COMPARISON.csv", index=False)
    print("\nModel Comparison Table:")
    print(df_comp.to_string(index=False))
    
    # Save amplitude OOF predictions
    df_amp_out = pd.DataFrame({
        "mutation_identifier": df["mutation_identifier"],
        "complex_id": df["complex_id"],
        "cv_fold": df["cv_fold"],
        "y_true": y_true,
        "y_stage76": y_s76,
        "residual_s76": target_res,
        "c_Model_A": oof_c_A,
        "c_Model_B": oof_c_B,
        "c_Model_C": oof_c_C,
        "c_Model_D": oof_c_D,
        "c_Model_E": oof_c_E,
        "pred_mag_E": oof_mag_E
    })
    df_amp_out.to_parquet("results/stage94/stage94_amplitude_oof.parquet", index=False)
    print(f"\nSaved results/stage94/STAGE94_MODEL_COMPARISON.csv and stage94_amplitude_oof.parquet")
    print("=" * 80)

if __name__ == "__main__":
    main()
