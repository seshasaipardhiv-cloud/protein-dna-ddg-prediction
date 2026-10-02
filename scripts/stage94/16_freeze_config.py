"""
Stage 94 - Script 16: Freeze Configuration & Train Production Models
Author: Antigravity AI
Date: October 2026

Mission:
1. Freeze all features, hyperparameters, and decision policies into STAGE94_FROZEN_CONFIG.json.
2. Fit production models on the entire development cohort (N=1,180):
   - Production Model C (Base Amplitude)
   - Production Expected Utility Regressor (Defer Policy)
   - Production Tail Specialist
3. Compute SHA-256 cryptographic hash of configuration.
4. Save models to results/stage94/stage94_production_models.pkl.
"""

import os
import json
import hashlib
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

def main():
    print("=" * 80)
    print("STAGE 94 - STEP 16: FREEZE CONFIGURATION & TRAIN PRODUCTION MODELS")
    print("=" * 80)
    
    feat_path = "results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet"
    defer_path = "results/stage94/stage94_defer_decisions.parquet"
    
    df_feat = pd.read_parquet(feat_path)
    df_defer = pd.read_parquet(defer_path)
    
    exclude_cols = [
        "mutation_identifier", "canon_key", "complex_id", "pdb_id", "chain_id", "position",
        "wild_type", "mutant", "y_true", "y_stage76", "residual_s76", "cv_fold"
    ]
    feature_cols = [c for c in df_feat.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df_feat[c])]
    
    X_dev = df_feat[feature_cols].values
    y_true_dev = df_feat["y_true"].values
    y_s76_dev = df_feat["y_stage76"].values
    res_dev = y_true_dev - y_s76_dev
    
    print(f"Training production models on N={len(df_feat)} development mutations across {len(feature_cols)} features...")
    
    # 1. Production Base Amplitude Model (Model C)
    prod_model_c = HistGradientBoostingRegressor(
        max_depth=2,
        min_samples_leaf=40,
        l2_regularization=12.0,
        learning_rate=0.03,
        max_iter=60,
        random_state=42
    )
    prod_model_c.fit(X_dev, res_dev)
    c_pred_dev = prod_model_c.predict(X_dev)
    
    # 2. Production Expected Utility Model
    u_true_dev = 2.0 * res_dev * c_pred_dev - c_pred_dev ** 2
    prod_model_u = HistGradientBoostingRegressor(
        max_depth=2,
        min_samples_leaf=40,
        l2_regularization=20.0,
        learning_rate=0.03,
        max_iter=50,
        random_state=42
    )
    prod_model_u.fit(X_dev, u_true_dev)
    
    # 3. Production Tail Specialist
    is_tail_dev = (np.abs(res_dev) >= 2.0).astype(int)
    prod_tail_clf = HistGradientBoostingClassifier(
        max_depth=3,
        min_samples_leaf=25,
        l2_regularization=20.0,
        learning_rate=0.03,
        max_iter=60,
        random_state=42
    )
    prod_tail_clf.fit(X_dev, is_tail_dev)
    
    prod_tail_reg = HistGradientBoostingRegressor(
        max_depth=2,
        min_samples_leaf=20,
        l2_regularization=15.0,
        learning_rate=0.03,
        max_iter=70,
        random_state=42
    )
    prod_tail_reg.fit(X_dev, res_dev, sample_weight=1.0 + np.abs(res_dev))
    
    # Save models
    prod_bundle = {
        "feature_cols": feature_cols,
        "base_model": prod_model_c,
        "utility_model": prod_model_u,
        "tail_clf": prod_tail_clf,
        "tail_reg": prod_tail_reg,
        "tau_base": 0.0,
        "tau_tail": 0.05
    }
    bundle_path = "results/stage94/stage94_production_models.pkl"
    with open(bundle_path, "wb") as f:
        pickle.dump(prod_bundle, f)
    print(f"Saved production models bundle -> {bundle_path}")
    
    # Frozen Configuration
    config = {
        "stage": 94,
        "name": "Stage94 Mechanism-Conditioned Residual Amplitude Transport",
        "date_frozen": "October 2026",
        "architecture": {
            "base_amplitude_model": "HistGradientBoostingRegressor(max_depth=2, min_samples_leaf=40, l2=12.0, lr=0.03, max_iter=60)",
            "expected_utility_model": "HistGradientBoostingRegressor(max_depth=2, min_samples_leaf=40, l2=20.0, lr=0.03, max_iter=50)",
            "tail_classifier": "HistGradientBoostingClassifier(max_depth=3, min_samples_leaf=25, l2=20.0, lr=0.03, max_iter=60)",
            "tail_regressor": "HistGradientBoostingRegressor(max_depth=2, min_samples_leaf=20, l2=15.0, lr=0.03, max_iter=70)"
        },
        "decision_policy": {
            "rule": "If E[U_tail] > 0.05 and E[U_tail] > E[U_base] -> TAIL CORRECT; else if E[U_base] > 0.0 -> CORRECT; else -> BASE (DEFER)",
            "tau_base": 0.0,
            "tau_tail": 0.05
        },
        "features": {
            "n_features": len(feature_cols),
            "feature_list": feature_cols
        },
        "development_reference": {
            "n_mutations": 1180,
            "n_complexes": 258,
            "s76_sse": 1281.9364,
            "s94_sse": 1268.5966,
            "delta_sse": -13.3398,
            "delta_r2": +0.008953,
            "delta_mae": -0.0147
        },
        "benchmark_reference_lockbox": {
            "n_mutations": 976,
            "n_complexes": 93,
            "sst": 1444.0118,
            "stage76_sse": 1010.6647,
            "stage76_r2": 0.300099,
            "acceptance_criterion": "SSE_benchmark < 1010.6647"
        }
    }
    
    config_bytes = json.dumps(config, indent=2, sort_keys=True).encode("utf-8")
    sha256_hash = hashlib.sha256(config_bytes).hexdigest()
    config["cryptographic_hash_sha256"] = sha256_hash
    
    config_path = "results/stage94/STAGE94_FROZEN_CONFIG.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
        
    print(f"Frozen configuration written -> {config_path}")
    print(f"Cryptographic SHA-256 Hash: {sha256_hash}")
    print("=" * 80)

if __name__ == "__main__":
    main()
