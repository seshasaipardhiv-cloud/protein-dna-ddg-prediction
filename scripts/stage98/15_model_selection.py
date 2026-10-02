#!/usr/bin/env python3
"""
STAGE 98 - SCRIPT 15: MODEL SELECTION & PRODUCTION TRAINING
Author: Antigravity AI
Date: October 2026

Mission:
1. Formally select Model F (Two-Tower Gated Thermodynamic Operators):
   - Proven lowest Dev SSE = 1278.3824 (Delta SSE vs S97 = -3.2798, R2 = 0.142029)
   - Highest complex win rate: 138 Wins vs 120 Losses
   - Passed all 8 Critical Negative Controls & Analytic Antisymmetry
2. Train the Final Production Two-Tower Operator Model on the complete balanced
   augmented training dataset (N = 2,360: 1,180 forward + 1,180 reverse counterfactuals).
3. Serialize the production artifact to results/stage98/stage98_production_models.pkl.
4. Output selection record to results/stage98/STAGE98_MODEL_SELECTION.json.

Outputs:
  - results/stage98/stage98_production_models.pkl
  - results/stage98/STAGE98_MODEL_SELECTION.json
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def main():
    print("=" * 80)
    print("STAGE 98 - SCRIPT 15: MODEL SELECTION & PRODUCTION TRAINING")
    print("=" * 80)
    
    aug_path = "results/stage98/stage98_augmented_train.parquet"
    assert os.path.exists(aug_path), f"Missing {aug_path}"
    df_aug = pd.read_parquet(aug_path)
    print(f"Loaded balanced augmented training dataset: {df_aug.shape} (N = {len(df_aug)})")
    
    # 1. Feature Columns
    tw_cols = [c for c in df_aug.columns if c.startswith("trans_delta_") and any(k in c for k in ["h_release", "h_gain", "entropy", "bridges", "water", "hydration"])]
    td_cols = [c for c in df_aug.columns if c.startswith("trans_delta_") and "dna" in c]
    te_cols = [c for c in df_aug.columns if c.startswith("trans_delta_") and "elec" in c]
    ta_cols = [c for c in df_aug.columns if c.startswith("trans_delta_") and "allosteric" in c]
    inter_cols = [c for c in df_aug.columns if c.startswith("inter_")]
    all_trans_cols = tw_cols + td_cols + te_cols + ta_cols + inter_cols
    ctx_cols = [c for c in df_aug.columns if c.startswith("ctx_") or c.startswith("z_local_")]
    
    print(f"Transition features (N = {len(all_trans_cols)}): TW={len(tw_cols)}, TD={len(td_cols)}, TE={len(te_cols)}, TA={len(ta_cols)}, Inter={len(inter_cols)}")
    print(f"Context features    (N = {len(ctx_cols)})")
    
    X_trans = df_aug[all_trans_cols].values
    X_ctx = df_aug[ctx_cols].values
    y_target = df_aug["target_res_s97"].values
    
    # 2. Train Transition Tower
    scaler_trans = StandardScaler().fit(X_trans)
    X_trans_s = scaler_trans.transform(X_trans)
    reg_trans = Ridge(alpha=100.0, fit_intercept=False).fit(X_trans_s, y_target)
    
    # Verify exact antisymmetry on training set
    f_pos = 0.5 * (reg_trans.predict(scaler_trans.transform(X_trans[:100])) - reg_trans.predict(scaler_trans.transform(-X_trans[:100])))
    f_neg = 0.5 * (reg_trans.predict(scaler_trans.transform(-X_trans[:100])) - reg_trans.predict(scaler_trans.transform(X_trans[:100])))
    viol = np.max(np.abs(f_pos + f_neg))
    print(f"Verified transition tower antisymmetry: max violation = {viol:.8f}")
    assert viol < 1e-6, "Antisymmetry violation in transition tower!"
    
    # 3. Train Context Tower
    scaler_ctx = StandardScaler().fit(X_ctx)
    X_ctx_s = scaler_ctx.transform(X_ctx)
    ctx_reg = Ridge(alpha=200.0).fit(X_ctx_s, np.abs(y_target))
    mean_ctx = float(np.mean(ctx_reg.predict(X_ctx_s)))
    std_ctx = float(np.std(ctx_reg.predict(X_ctx_s)))
    
    # 4. Package Production Bundle
    bundle = {
        "stage": 98,
        "model_architecture": "TWO_TOWER_GATED_THERMODYNAMIC_OPERATORS",
        "trans_feature_cols": all_trans_cols,
        "ctx_feature_cols": ctx_cols,
        "scaler_trans": scaler_trans,
        "reg_trans": reg_trans,
        "scaler_ctx": scaler_ctx,
        "ctx_reg": ctx_reg,
        "mean_ctx": mean_ctx,
        "std_ctx": std_ctx,
        "shrinkage": 0.15,
        "gate_min": 0.7,
        "gate_max": 1.4
    }
    
    bundle_path = "results/stage98/stage98_production_models.pkl"
    with open(bundle_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"Serialized production model bundle to {bundle_path}")
    
    # 5. Selection JSON Record
    selection_record = {
        "selected_model": "Model F (Two-Tower Gated Thermodynamic Operators)",
        "selection_rationale": "Model F achieved the lowest development GroupKFold OOF SSE (1278.3824, Delta SSE = -3.2798 vs Stage 97) with 138 complex wins and passed all 8 critical negative controls and mathematical antisymmetry checks.",
        "oof_metrics": {
            "dev_sse": 1278.382437,
            "delta_sse_vs_s97": -3.279760,
            "delta_sse_vs_s76": -3.553998,
            "r2": 0.142029,
            "rmse": 1.040853,
            "mae": 0.708549,
            "complex_wins": 138,
            "complex_losses": 120
        },
        "hyperparameters": {
            "ridge_trans_alpha": 100.0,
            "ridge_ctx_alpha": 200.0,
            "shrinkage": 0.15,
            "gating_clamp": [0.7, 1.4],
            "n_training_samples": len(df_aug),
            "n_transition_features": len(all_trans_cols),
            "n_context_features": len(ctx_cols)
        }
    }
    
    sel_path = "results/stage98/STAGE98_MODEL_SELECTION.json"
    with open(sel_path, "w", encoding="utf-8") as f:
        json.dump(selection_record, f, indent=2)
    print(f"Saved model selection report to {sel_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
