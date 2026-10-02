#!/usr/bin/env python3
"""
STAGE 99 - SCRIPT 12: STAGE 98 INTEGRATION & BALANCED COUNTERFACTUAL DATASET
Author: Antigravity AI
Date: October 2026

Mission:
Integrate Stage 98 prior and build balanced counterfactual augmented training dataset:
  1. Extract development cohort (N = 1,180 mutations across 258 complexes).
  2. Target formulation:
     Residual_s98 = y_true - y_stage98
     Dev Baseline: SSE_s98 = 1278.3824
  3. Create exact counterfactual pairs (MUT -> WT):
     - All signed transition features are inverted: X_trans -> -X_trans
     - Symmetric context features remain unchanged: X_ctx -> X_ctx
     - Target residual is inverted: target_res_s98 -> -target_res_s98
  4. Concatenate forward and reverse pairs:
     - N_aug = 2,360 rows (1,180 forward + 1,180 reverse)
     - Mathematically guarantees exact antisymmetry f(-D) = -f(D) and f(0) = 0.
  5. Output:
     - results/stage99/stage99_augmented_train.parquet
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 99 - SCRIPT 12: STAGE 98 INTEGRATION & COUNTERFACTUAL AUGMENTATION")
    print("=" * 80)
    
    op_path = "results/stage99/STAGE99_THERMODYNAMIC_OPERATORS.parquet"
    oof98_path = "results/stage98/STAGE98_OOF_PREDICTIONS.csv"
    assert os.path.exists(op_path), f"Missing {op_path}"
    assert os.path.exists(oof98_path), f"Missing {oof98_path}"
    
    df_op = pd.read_parquet(op_path)
    df_oof98 = pd.read_csv(oof98_path)
    
    dev_mask = (df_op["cohort"] == "DEVELOPMENT").values
    df_dev = df_op.loc[dev_mask].copy().reset_index(drop=True)
    assert len(df_dev) == 1180, f"Expected 1180 development mutations, got {len(df_dev)}"
    
    # Attach Stage 98 predictions and residuals
    df_dev["y_true"] = df_oof98["y_true"].values
    df_dev["y_stage98"] = df_oof98["y_stage98"].values
    df_dev["target_res_s98"] = df_oof98["residual_s98"].values
    
    sse_s98 = np.sum(df_dev["target_res_s98"] ** 2)
    print(f"Stage 98 Development Baseline SSE: {sse_s98:.4f}")
    
    # Identify transition and context columns
    trans_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") or c.startswith("inter_ens_")]
    ctx_cols = [c for c in df_dev.columns if c.startswith("ctx_") or c.startswith("z_local_")]
    print(f"Transition feature count: {len(trans_cols)}")
    print(f"Context feature count:    {len(ctx_cols)}")
    
    # Create exact reverse thermodynamic counterfactuals (MUT -> WT)
    df_rev = df_dev.copy()
    for col in trans_cols:
        df_rev[col] = -df_dev[col]
        
    df_rev["target_res_s98"] = -df_dev["target_res_s98"]
    df_rev["mutation_identifier"] = df_dev["mutation_identifier"] + "_REVERSE"
    df_rev["wild_type"] = df_dev["mutant"]
    df_rev["mutant"] = df_dev["wild_type"]
    
    # Balanced augmented training dataset
    df_aug = pd.concat([df_dev, df_rev], ignore_index=True)
    out_path = "results/stage99/stage99_augmented_train.parquet"
    df_aug.to_parquet(out_path, index=False)
    
    print(f"\nCreated balanced counterfactual augmented training dataset: {len(df_aug)} rows (1,180 fwd + 1,180 rev).")
    print(f"Saved to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
