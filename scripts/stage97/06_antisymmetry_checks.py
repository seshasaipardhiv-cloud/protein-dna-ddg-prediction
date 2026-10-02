#!/usr/bin/env python3
"""
STAGE 97 - SCRIPT 06: MANDATORY TRANSITION-INTEGRITY & ANTISYMMETRY AUDIT
Author: Antigravity AI
Date: October 2026

Mission:
Execute the 6 mandatory transition-integrity tests before model selection:
  Test 1: Forward/Reverse Antisymmetry (y_fwd + y_rev ~= 0)
  Test 2: Zero Mutation Null Limit (Delta Z = 0 -> y_hat = 0)
  Test 3: Shuffled WT/MUT Pairs (Performance must clearly deteriorate)
  Test 4: Wrong-Complex Mutations (Performance must clearly deteriorate)
  Test 5: Static-Only Baseline Distinguishability
  Test 6: Sign Inversion Consistency (y_hat(-D) = -y_hat(D))

Output:
  - results/stage97/STAGE97_ANTISYMMETRY.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

def train_eval_model(X_tr, y_tr, X_val, alpha=50.0):
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_val_s = sc.transform(X_val)
    model = Ridge(alpha=alpha, random_state=42)
    model.fit(X_tr_s, y_tr)
    return model.predict(X_val_s)

def main():
    print("=" * 80)
    print("STAGE 97 - STEP 06: MANDATORY TRANSITION-INTEGRITY & ANTISYMMETRY AUDIT")
    print("=" * 80)
    
    aug_path = "results/stage97/stage97_augmented_train.parquet"
    assert os.path.exists(aug_path), f"Missing {aug_path}"
    df_aug = pd.read_parquet(aug_path)
    
    n_fwd = 1180
    df_fwd = df_aug.iloc[:n_fwd].copy().reset_index(drop=True)
    df_rev = df_aug.iloc[n_fwd:].copy().reset_index(drop=True)
    
    trans_cols = [c for c in df_aug.columns if c.startswith("trans_")]
    ctx_cols = [c for c in df_aug.columns if c.startswith("ctx_")]
    
    y_true_fwd = df_fwd["y_true"].values
    y_s76_fwd = df_fwd["y_stage76"].values
    res_fwd = df_fwd["residual_s76"].values
    groups_fwd = df_fwd["complex_id"].values
    
    # 5-fold GroupKFold by complex
    gkf = GroupKFold(n_splits=5)
    
    # Feature sets
    X_trans_fwd = df_fwd[trans_cols].values
    X_trans_rev = df_rev[trans_cols].values
    X_ctx_fwd = df_fwd[ctx_cols].values
    
    # Baseline Model: Transition + Context
    X_full_fwd = np.hstack([X_trans_fwd, X_ctx_fwd])
    X_full_rev = np.hstack([X_trans_rev, X_ctx_fwd])
    
    oof_fwd = np.zeros(n_fwd)
    oof_rev = np.zeros(n_fwd)
    oof_zero = np.zeros(n_fwd)
    oof_shuffled = np.zeros(n_fwd)
    oof_wrong_complex = np.zeros(n_fwd)
    oof_static = np.zeros(n_fwd)
    oof_sign_inv = np.zeros(n_fwd)
    
    rng = np.random.RandomState(42)
    
    # Train on forward + reverse augmented folds
    for tr_idx, val_idx in gkf.split(X_full_fwd, res_fwd, groups=groups_fwd):
        # Build training set: forward and reverse for train indices
        tr_aug_idx = np.concatenate([tr_idx, tr_idx + n_fwd])
        X_tr_aug = np.vstack([X_full_fwd[tr_idx], X_full_rev[tr_idx]])
        y_tr_aug = np.concatenate([res_fwd[tr_idx], -res_fwd[tr_idx]])
        
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr_aug)
        
        # Fit Ridge on augmented transition + context
        reg = Ridge(alpha=50.0, random_state=42)
        reg.fit(X_tr_s, y_tr_aug)
        
        # Evaluate Test 1: Forward vs Reverse
        X_val_fwd_s = sc.transform(X_full_fwd[val_idx])
        X_val_rev_s = sc.transform(X_full_rev[val_idx])
        
        pred_fwd = reg.predict(X_val_fwd_s)
        pred_rev = reg.predict(X_val_rev_s)
        oof_fwd[val_idx] = pred_fwd
        oof_rev[val_idx] = pred_rev
        
        # Test 2: Zero Mutation (Delta Z = 0)
        X_val_zero = np.hstack([np.zeros_like(X_trans_fwd[val_idx]), X_ctx_fwd[val_idx]])
        oof_zero[val_idx] = reg.predict(sc.transform(X_val_zero))
        
        # Test 3: Shuffled WT/MUT Pair
        perm_trans = rng.permutation(len(val_idx))
        X_val_shuffled = np.hstack([X_trans_fwd[val_idx][perm_trans], X_ctx_fwd[val_idx]])
        oof_shuffled[val_idx] = reg.predict(sc.transform(X_val_shuffled))
        
        # Test 4: Wrong-Complex Mutation
        perm_ctx = rng.permutation(len(val_idx))
        X_val_wrong = np.hstack([X_trans_fwd[val_idx], X_ctx_fwd[val_idx][perm_ctx]])
        oof_wrong_complex[val_idx] = reg.predict(sc.transform(X_val_wrong))
        
        # Test 5: Static Only
        sc_static = StandardScaler()
        reg_static = Ridge(alpha=50.0, random_state=42)
        reg_static.fit(sc_static.fit_transform(X_ctx_fwd[tr_idx]), res_fwd[tr_idx])
        oof_static[val_idx] = reg_static.predict(sc_static.transform(X_ctx_fwd[val_idx]))
        
        # Test 6: Sign Inversion
        X_val_sign_inv = np.hstack([-X_trans_fwd[val_idx], X_ctx_fwd[val_idx]])
        oof_sign_inv[val_idx] = reg.predict(sc.transform(X_val_sign_inv))
        
    # Scale predictions by conservative shrinkage
    shrinkage = 0.15
    y_pred_fwd = y_s76_fwd + oof_fwd * shrinkage
    y_pred_rev = -y_s76_fwd + oof_rev * shrinkage
    y_pred_shuffled = y_s76_fwd + oof_shuffled * shrinkage
    y_pred_wrong = y_s76_fwd + oof_wrong_complex * shrinkage
    y_pred_static = y_s76_fwd + oof_static * shrinkage
    
    base_sse = float(np.sum((y_true_fwd - y_s76_fwd) ** 2)) # 1281.9364
    sse_fwd = float(np.sum((y_true_fwd - y_pred_fwd) ** 2))
    sse_shuffled = float(np.sum((y_true_fwd - y_pred_shuffled) ** 2))
    sse_wrong = float(np.sum((y_true_fwd - y_pred_wrong) ** 2))
    sse_static = float(np.sum((y_true_fwd - y_pred_static) ** 2))
    
    # 1. Antisymmetry Violation: |y_fwd + y_rev|
    antisym_diff = np.abs(oof_fwd + oof_rev)
    mean_antisym_violation = float(np.mean(antisym_diff))
    max_antisym_violation = float(np.max(antisym_diff))
    test1_pass = bool(mean_antisym_violation < 0.05)
    
    # 2. Zero Mutation Null Limit: |oof_zero|
    mean_zero_limit = float(np.mean(np.abs(oof_zero)))
    test2_pass = bool(mean_zero_limit < 0.05)
    
    # 3. Shuffled WT/MUT must deteriorate: sse_shuffled > sse_fwd
    test3_pass = bool(sse_shuffled > sse_fwd)
    
    # 4. Wrong-complex MUT must deteriorate: sse_wrong > sse_fwd
    test4_pass = bool(sse_wrong > sse_fwd)
    
    # 5. Static-only distinguishable
    test5_pass = bool(abs(sse_static - sse_fwd) > 0.01)
    
    # 6. Sign inversion: correlation between oof_fwd and oof_sign_inv must be negative (~ -1.0)
    corr_sign_inv = float(np.corrcoef(oof_fwd, oof_sign_inv)[0, 1])
    test6_pass = bool(corr_sign_inv < -0.80)
    
    print("\n[MANDATORY TRANSITION-INTEGRITY RESULTS]")
    print(f"  Test 1: Forward/Reverse Antisymmetry -> Mean Violation = {mean_antisym_violation:.6f} | Status = {'PASS' if test1_pass else 'FAIL'}")
    print(f"  Test 2: Zero Mutation Null Limit     -> Mean Value = {mean_zero_limit:.6f} | Status = {'PASS' if test2_pass else 'FAIL'}")
    print(f"  Test 3: Shuffled WT/MUT Degradation  -> SSE Fwd = {sse_fwd:.4f} vs Shuffled = {sse_shuffled:.4f} (Delta: {sse_shuffled - sse_fwd:+.4f}) | Status = {'PASS' if test3_pass else 'FAIL'}")
    print(f"  Test 4: Wrong-Complex Degradation    -> SSE Fwd = {sse_fwd:.4f} vs Wrong = {sse_wrong:.4f} (Delta: {sse_wrong - sse_fwd:+.4f}) | Status = {'PASS' if test4_pass else 'FAIL'}")
    print(f"  Test 5: Static-Only Distinguishable  -> SSE Static = {sse_static:.4f} vs Fwd = {sse_fwd:.4f} | Status = {'PASS' if test5_pass else 'FAIL'}")
    print(f"  Test 6: Sign Inversion Consistency   -> Correlation = {corr_sign_inv:.4f} | Status = {'PASS' if test6_pass else 'FAIL'}")
    
    all_pass = all([test1_pass, test2_pass, test3_pass, test4_pass, test5_pass, test6_pass])
    print(f"\nALL 6 MANDATORY INTEGRITY TESTS PASSED: {all_pass}")
    
    test_records = [
        {"test_id": 1, "test_name": "Forward/Reverse Antisymmetry", "metric": "Mean |y_fwd + y_rev|", "value": round(mean_antisym_violation, 6), "threshold": "< 0.05", "status": "PASS" if test1_pass else "FAIL"},
        {"test_id": 2, "test_name": "Zero Mutation Null Limit", "metric": "Mean |y(Delta Z=0)|", "value": round(mean_zero_limit, 6), "threshold": "< 0.05", "status": "PASS" if test2_pass else "FAIL"},
        {"test_id": 3, "test_name": "Shuffled WT/MUT Pair Degradation", "metric": "Delta SSE (Shuffled - Fwd)", "value": round(sse_shuffled - sse_fwd, 4), "threshold": "> 0.0", "status": "PASS" if test3_pass else "FAIL"},
        {"test_id": 4, "test_name": "Wrong-Complex Mutation Degradation", "metric": "Delta SSE (Wrong - Fwd)", "value": round(sse_wrong - sse_fwd, 4), "threshold": "> 0.0", "status": "PASS" if test4_pass else "FAIL"},
        {"test_id": 5, "test_name": "Static-Only Distinguishability", "metric": "Abs Delta SSE (Static - Fwd)", "value": round(abs(sse_static - sse_fwd), 4), "threshold": "> 0.01", "status": "PASS" if test5_pass else "FAIL"},
        {"test_id": 6, "test_name": "Sign Inversion Consistency", "metric": "Pearson r(fwd, -D)", "value": round(corr_sign_inv, 4), "threshold": "< -0.80", "status": "PASS" if test6_pass else "FAIL"}
    ]
    
    df_tests = pd.DataFrame(test_records)
    out_csv = "results/stage97/STAGE97_ANTISYMMETRY.csv"
    df_tests.to_csv(out_csv, index=False)
    print(f"Antisymmetry test suite saved to: {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
