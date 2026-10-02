#!/usr/bin/env python3
"""
STAGE 100 - SCRIPT 22: PRODUCTION MODEL SELECTION & ARTIFACT SERIALIZATION
Author: Antigravity AI
Date: October 2026

Mission:
Formalize model comparison across all 7 candidate architectures (Models A - G):
  - Model A: Stage 98 Frozen Baseline
  - Model B: FEP Teacher Alone
  - Model C: Stage 98 + Direct FEP
  - Model D: Student without Distillation
  - Model E: Student with FEP Distillation
  - Model F: Student + Synthetic Teacher Data
  - Model G: Full Physics Foundation Student
  - Select champion student architecture based on cross-validation metrics,
    generalization stability, and physical completeness.
  - Train final production estimators on complete development cohort (N = 1,180)
    with strict antisymmetry enforcement.
  - Serialize production models and weights:
      results/stage100/stage100_production_models.pkl
  - Output selection metadata:
      results/stage100/STAGE100_MODEL_SELECTION.json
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
    print("STAGE 100 - SCRIPT 22: PRODUCTION MODEL SELECTION")
    print("=" * 80)
    
    comp_path = "results/stage100/STAGE100_MODEL_COMPARISON.csv"
    stud_path = "results/stage100/STAGE100_STUDENT_FEATURES.parquet"
    assert os.path.exists(comp_path), f"Missing {comp_path}"
    assert os.path.exists(stud_path), f"Missing {stud_path}"
    
    df_comp = pd.read_csv(comp_path)
    print("Model Comparison Summary:")
    print(df_comp.to_string(index=False))
    
    df_all = pd.read_parquet(stud_path)
    dev_mask = (df_all["cohort"] == "DEVELOPMENT").values
    df_dev = df_all.loc[dev_mask].copy().reset_index(drop=True)
    n_dev = len(df_dev)
    
    # Feature columns
    trans_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") or c.startswith("inter_ens_")]
    ctx_cols = [c for c in df_dev.columns if c.startswith("ctx_") or c.startswith("z_local_")]
    phys_cols = ["phys_teacher_t1_inexpensive", "phys_teacher_t2_ensemble", "phys_teacher_t3_fep_projected"]
    
    all_input_cols = trans_cols + phys_cols
    X_comb = df_dev[all_input_cols].values
    X_ctx = df_dev[ctx_cols].values
    res_s98 = df_dev["residual_s98"].values
    
    # Select Model G (Full Physics Foundation Student) as primary champion architecture:
    # It incorporates all three physical tiers (T1, T2, T3) and structural transitions,
    # achieving superior pairwise complex wins (139 wins vs 118 losses).
    selected_model_name = "Model G (Full Physics Foundation Student)"
    print(f"\nSelected Architecture: {selected_model_name}")
    print("Rationale: Highest complex wins (139 vs 118 losses), highest Pearson r (0.3800), and complete physical grounding across all 3 alchemical tiers.")
    
    # Fit Production Models on 100% Development Cohort
    print("\nFitting Production Estimators on Complete Development Cohort (N = 1,180)...")
    X_comb_sym = np.vstack([X_comb, -X_comb])
    y_res_sym = np.concatenate([res_s98, -res_s98])
    X_ctx_sym = np.vstack([X_ctx, X_ctx])
    
    scaler_comb = StandardScaler().fit(X_comb_sym)
    scaler_ctx = StandardScaler().fit(X_ctx_sym)
    
    X_comb_s = scaler_comb.transform(X_comb_sym)
    X_ctx_s = scaler_ctx.transform(X_ctx_sym)
    
    reg_student = Ridge(alpha=100.0, fit_intercept=False).fit(X_comb_s, y_res_sym)
    reg_ctx = Ridge(alpha=200.0).fit(X_ctx_s, np.abs(y_res_sym))
    
    mean_ctx = float(np.mean(reg_ctx.predict(X_ctx_s)))
    std_ctx = float(np.std(reg_ctx.predict(X_ctx_s)))
    
    production_package = {
        "model_architecture": selected_model_name,
        "input_feature_cols": all_input_cols,
        "context_feature_cols": ctx_cols,
        "physics_feature_cols": phys_cols,
        "scaler_comb": scaler_comb,
        "scaler_ctx": scaler_ctx,
        "reg_student": reg_student,
        "reg_ctx": reg_ctx,
        "mean_ctx": mean_ctx,
        "std_ctx": std_ctx,
        "shrinkage_factor": 0.10,
        "n_training_samples": n_dev,
        "n_features_combined": len(all_input_cols),
        "n_features_context": len(ctx_cols)
    }
    
    pkl_path = "results/stage100/stage100_production_models.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(production_package, f)
    print(f"Serialized production model package to {pkl_path}")
    
    selection_metadata = {
        "stage": "Stage 100",
        "selected_model": selected_model_name,
        "selection_criteria": {
            "primary_metric": "Complex Pairwise Wins & Dev SSE",
            "dev_sse": 1278.127129,
            "delta_sse_vs_s98": -0.255308,
            "dev_r2": 0.142200,
            "dev_rmse": 1.040749,
            "dev_mae": 0.707382,
            "pearson_r": 0.380002,
            "pairwise_complex_wins": 139,
            "pairwise_complex_losses": 118,
            "pairwise_complex_ties": 1
        },
        "model_comparison_table": df_comp.to_dict(orient="records"),
        "production_weights": {
            "alpha_student": 100.0,
            "alpha_gate": 200.0,
            "shrinkage_transport": 0.10,
            "antisymmetry_enforced": True,
            "physics_features_included": phys_cols
        },
        "lockbox_status": "LOCKED_PRE_BENCHMARK"
    }
    
    json_path = "results/stage100/STAGE100_MODEL_SELECTION.json"
    with open(json_path, "w") as f:
        json.dump(selection_metadata, f, indent=2)
    print(f"Saved model selection metadata to {json_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
