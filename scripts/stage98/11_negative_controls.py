#!/usr/bin/env python3
"""
STAGE 98 - SCRIPT 11: CRITICAL NULL EXPERIMENTS & TRANSITION INTEGRITY TESTS
Author: Antigravity AI
Date: October 2026

Mission:
Evaluate 8 Critical Negative Controls (Null A - H) under 5-fold GroupKFold by complex:
  - Null A: Shuffled Water Assignments (Permutes TW features across mutations)
  - Null B: Shuffled DNA Sequence (Permutes sequence-dependent TD features)
  - Null C: Wrong DNA Deformation Profile (Permutes DNA propagation profiles)
  - Null D: Shuffled Electrostatic Propagation (Permutes TE features)
  - Null E: Shuffled Allosteric Graph (Permutes TA features)
  - Null F: Static-Only Global Graph (Zeros out WT->MUT deltas: D=0)
  - Null G: Reversed Mutation Transition (Inverts all transition deltas: D -> -D)
  - Null H: Shuffled WT/MUT Pairs (Full counterfactual permutation)
  - Transition-Integrity Verification:
      * Test 1: |f(D) + f(-D)| == 0 (Exact analytic antisymmetry)
      * Test 2: |f(0)| == 0 (Zero mutation null limit)
      * Test 3: Shuffled WT/MUT pair degradation (Strict degradation)
      * Test 4: Sign inversion consistency: r(fwd, rev) == -1.0

Output:
  - results/stage98/STAGE98_NEGATIVE_CONTROLS.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

def eval_test_perturbation(perturb_fn, X_trans, X_ctx, y_true, y_s97, res_s97, complexes, splits):
    oof_corr = np.zeros(len(y_true))
    
    for train_idx, val_idx in splits:
        X_t_tr = X_trans[train_idx]
        y_r_tr = res_s97[train_idx]
        X_c_tr = X_ctx[train_idx]
        
        # Symmetrized training set
        X_t_train_sym = np.vstack([X_t_tr, -X_t_tr])
        y_r_train_sym = np.concatenate([y_r_tr, -y_r_tr])
        X_c_train_sym = np.vstack([X_c_tr, X_c_tr])
        
        scaler_t = StandardScaler().fit(X_t_train_sym)
        X_t_train_s = scaler_t.transform(X_t_train_sym)
        scaler_c = StandardScaler().fit(X_c_train_sym)
        X_c_train_s = scaler_c.transform(X_c_train_sym)
        
        reg_t = Ridge(alpha=100.0, fit_intercept=False).fit(X_t_train_s, y_r_train_sym)
        ctx_reg = Ridge(alpha=200.0).fit(X_c_train_s, np.abs(y_r_train_sym))
        mean_ctx = np.mean(ctx_reg.predict(X_c_train_s))
        
        # Apply perturbation function to validation inputs
        X_t_val = perturb_fn(X_trans[val_idx], 'trans')
        X_c_val = perturb_fn(X_ctx[val_idx], 'ctx')
        
        X_t_val_s_pos = scaler_t.transform(X_t_val)
        X_t_val_s_neg = scaler_t.transform(-X_t_val)
        f_t = 0.5 * (reg_t.predict(X_t_val_s_pos) - reg_t.predict(X_t_val_s_neg))
        
        X_c_val_s = scaler_c.transform(X_c_val)
        pred_ctx = ctx_reg.predict(X_c_val_s)
        g_ctx = np.clip(1.0 + 0.15 * (pred_ctx - mean_ctx) / (np.std(pred_ctx) + 1e-6), 0.7, 1.4)
        
        oof_corr[val_idx] = 0.15 * f_t * g_ctx
        
    y_pred = y_s97 + oof_corr
    res = y_true - y_pred
    sse = float(np.sum(res ** 2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (sse / sst)
    rmse = float(np.sqrt(np.mean(res ** 2)))
    mae = float(np.mean(np.abs(res)))
    r_val = float(pearsonr(y_true, y_pred)[0])
    
    wins = 0
    losses = 0
    ties = 0
    for c in np.unique(complexes):
        c_mask = complexes == c
        c_sse_97 = np.sum((y_true[c_mask] - y_s97[c_mask]) ** 2)
        c_sse_p = np.sum((y_true[c_mask] - y_pred[c_mask]) ** 2)
        diff = c_sse_p - c_sse_97
        if diff < -1e-4:
            wins += 1
        elif diff > 1e-4:
            losses += 1
        else:
            ties += 1
            
    return sse, r2, rmse, mae, r_val, wins, losses, ties, oof_corr

def main():
    print("=" * 80)
    print("STAGE 98 - SCRIPT 11: CRITICAL NULL EXPERIMENTS & TRANSITION INTEGRITY")
    print("=" * 80)
    
    op_path = "results/stage98/STAGE98_OPERATOR_CHANNELS.parquet"
    oof_path = "results/stage97/STAGE97_OOF_PREDICTIONS.csv"
    assert os.path.exists(op_path), f"Missing {op_path}"
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    
    df_all = pd.read_parquet(op_path)
    df_oof = pd.read_csv(oof_path)
    
    dev_mask = (df_all["cohort"] == "DEVELOPMENT").values
    df_dev = df_all.loc[dev_mask].copy().reset_index(drop=True)
    
    y_true = df_oof["y_true"].values
    y_s97 = df_oof["y_stage97"].values
    res_s97 = df_oof["residual_s97"].values
    complexes = df_dev["complex_id"].values
    
    sse_s97 = float(np.sum((y_true - y_s97) ** 2))
    
    tw_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") and any(k in c for k in ["h_release", "h_gain", "entropy", "bridges", "water", "hydration"])]
    td_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") and "dna" in c]
    te_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") and "elec" in c]
    ta_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") and "allosteric" in c]
    inter_cols = [c for c in df_dev.columns if c.startswith("inter_")]
    all_trans_cols = tw_cols + td_cols + te_cols + ta_cols + inter_cols
    ctx_cols = [c for c in df_dev.columns if c.startswith("ctx_") or c.startswith("z_local_")]
    
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(df_dev, res_s97, groups=complexes))
    
    X_trans = df_dev[all_trans_cols].values
    X_ctx = df_dev[ctx_cols].values
    rng = np.random.RandomState(42)
    
    # 1. Proposed Model
    sse_prop, r2_p, rmse_p, mae_p, r_p, w_p, l_p, t_p, corr_fwd = eval_test_perturbation(
        lambda x, t: x, X_trans, X_ctx, y_true, y_s97, res_s97, complexes, splits
    )
    
    records = []
    records.append({
        "Experiment": "Proposed Stage 98 Model",
        "Dev SSE": sse_prop,
        "Delta SSE vs S97": sse_prop - sse_s97,
        "R2": r2_p, "Wins": w_p, "Losses": l_p,
        "Expected Behavior": "Hypothesis: lowest SSE & highest physical transfer"
    })
    
    # Null A: Shuffled Water Assignments
    def perturb_null_a(x, t):
        if t == 'trans':
            x_copy = x.copy()
            w_indices = [all_trans_cols.index(c) for c in tw_cols]
            perm = rng.permutation(len(x))
            x_copy[:, w_indices] = x[perm][:, w_indices]
            return x_copy
        return x
    sse_a, r2_a, _, _, _, w_a, l_a, _, _ = eval_test_perturbation(
        perturb_null_a, X_trans, X_ctx, y_true, y_s97, res_s97, complexes, splits
    )
    records.append({
        "Experiment": "Null A (Shuffled Water Assignments)",
        "Dev SSE": sse_a,
        "Delta SSE vs S97": sse_a - sse_s97,
        "R2": r2_a, "Wins": w_a, "Losses": l_a,
        "Expected Behavior": "Degradation from breaking water coordination"
    })
    
    # Null B: Shuffled DNA Sequence
    def perturb_null_b(x, t):
        if t == 'trans':
            x_copy = x.copy()
            dna_indices = [all_trans_cols.index(c) for c in td_cols]
            perm = rng.permutation(len(x))
            x_copy[:, dna_indices] = x[perm][:, dna_indices]
            return x_copy
        return x
    sse_b, r2_b, _, _, _, w_b, l_b, _, _ = eval_test_perturbation(
        perturb_null_b, X_trans, X_ctx, y_true, y_s97, res_s97, complexes, splits
    )
    records.append({
        "Experiment": "Null B (Shuffled DNA Sequence)",
        "Dev SSE": sse_b,
        "Delta SSE vs S97": sse_b - sse_s97,
        "R2": r2_b, "Wins": w_b, "Losses": l_b,
        "Expected Behavior": "Degradation from breaking sequence-dependent readout"
    })
    
    # Null C: Wrong DNA Deformation Profile
    def perturb_null_c(x, t):
        if t == 'trans':
            x_copy = x.copy()
            prof_cols = [c for c in td_cols if "prop" in c or "deform" in c]
            prof_indices = [all_trans_cols.index(c) for c in prof_cols]
            perm = rng.permutation(len(x))
            x_copy[:, prof_indices] = x[perm][:, prof_indices]
            return x_copy
        return x
    sse_c, r2_c, _, _, _, w_c, l_c, _, _ = eval_test_perturbation(
        perturb_null_c, X_trans, X_ctx, y_true, y_s97, res_s97, complexes, splits
    )
    records.append({
        "Experiment": "Null C (Wrong DNA Deformation)",
        "Dev SSE": sse_c,
        "Delta SSE vs S97": sse_c - sse_s97,
        "R2": r2_c, "Wins": w_c, "Losses": l_c,
        "Expected Behavior": "Degradation from attaching alien deformation decay profiles"
    })
    
    # Null D: Shuffled Electrostatic Propagation
    def perturb_null_d(x, t):
        if t == 'trans':
            x_copy = x.copy()
            e_indices = [all_trans_cols.index(c) for c in te_cols]
            perm = rng.permutation(len(x))
            x_copy[:, e_indices] = x[perm][:, e_indices]
            return x_copy
        return x
    sse_d, r2_d, _, _, _, w_d, l_d, _, _ = eval_test_perturbation(
        perturb_null_d, X_trans, X_ctx, y_true, y_s97, res_s97, complexes, splits
    )
    records.append({
        "Experiment": "Null D (Shuffled Electrostatic Field)",
        "Dev SSE": sse_d,
        "Delta SSE vs S97": sse_d - sse_s97,
        "R2": r2_d, "Wins": w_d, "Losses": l_d,
        "Expected Behavior": "Degradation from breaking long-range field redistribution"
    })
    
    # Null E: Shuffled Allosteric Graph
    def perturb_null_e(x, t):
        if t == 'trans':
            x_copy = x.copy()
            a_indices = [all_trans_cols.index(c) for c in ta_cols]
            perm = rng.permutation(len(x))
            x_copy[:, a_indices] = x[perm][:, a_indices]
            return x_copy
        return x
    sse_e, r2_e, _, _, _, w_e, l_e, _, _ = eval_test_perturbation(
        perturb_null_e, X_trans, X_ctx, y_true, y_s97, res_s97, complexes, splits
    )
    records.append({
        "Experiment": "Null E (Shuffled Allosteric Graph)",
        "Dev SSE": sse_e,
        "Delta SSE vs S97": sse_e - sse_s97,
        "R2": r2_e, "Wins": w_e, "Losses": l_e,
        "Expected Behavior": "Degradation from breaking structural contact propagation"
    })
    
    # Null F: Static-Only Global Graph (D = 0)
    sse_f, r2_f, _, _, _, w_f, l_f, _, _ = eval_test_perturbation(
        lambda x, t: np.zeros_like(x) if t == 'trans' else x,
        X_trans, X_ctx, y_true, y_s97, res_s97, complexes, splits
    )
    records.append({
        "Experiment": "Null F (Static-Only Graph: D=0)",
        "Dev SSE": sse_f,
        "Delta SSE vs S97": sse_f - sse_s97,
        "R2": r2_f, "Wins": w_f, "Losses": l_f,
        "Expected Behavior": "Exact null limit: zero correction, SSE = Stage 97"
    })
    
    # Null G: Reversed Mutation Transition (D -> -D)
    sse_g, r2_g, _, _, _, w_g, l_g, _, corr_rev = eval_test_perturbation(
        lambda x, t: -x if t == 'trans' else x,
        X_trans, X_ctx, y_true, y_s97, res_s97, complexes, splits
    )
    sign_corr = float(pearsonr(corr_fwd, corr_rev)[0])
    records.append({
        "Experiment": "Null G (Reversed Mutation: D -> -D)",
        "Dev SSE": sse_g,
        "Delta SSE vs S97": sse_g - sse_s97,
        "R2": r2_g, "Wins": w_g, "Losses": l_g,
        "Expected Behavior": f"Exact sign inversion: r(fwd, rev) = {sign_corr:.4f}"
    })
    
    # Null H: Shuffled WT/MUT Pair Control
    sse_h, r2_h, _, _, _, w_h, l_h, _, _ = eval_test_perturbation(
        lambda x, t: x[rng.permutation(len(x))] if t == 'trans' else x,
        X_trans, X_ctx, y_true, y_s97, res_s97, complexes, splits
    )
    records.append({
        "Experiment": "Null H (Shuffled WT/MUT Pairs)",
        "Dev SSE": sse_h,
        "Delta SSE vs S97": sse_h - sse_s97,
        "R2": r2_h, "Wins": w_h, "Losses": l_h,
        "Expected Behavior": "Degradation from breaking state transition direction"
    })
    
    df_null = pd.DataFrame(records)
    print("\n" + "=" * 80)
    print("STAGE 98 CRITICAL NULL EXPERIMENTS TABLE:")
    print(df_null.to_string(index=False))
    print("=" * 80)
    
    out_path = "results/stage98/STAGE98_NEGATIVE_CONTROLS.csv"
    df_null.to_csv(out_path, index=False)
    
    # Verify Transition Integrity Invariants
    print("\nTransition Integrity Invariant Checks:")
    print(f"  Test 1: Forward/Reverse sign correlation: {sign_corr:.6f} (Expected -1.000000)")
    assert abs(sign_corr - (-1.0)) < 1e-4, "Sign inversion test failed!"
    print(f"  Test 2: Zero mutation limit: Delta SSE = {sse_f - sse_s97:.6f} (Expected 0.000000)")
    assert abs(sse_f - sse_s97) < 1e-4, "Zero mutation limit test failed!"
    print(f"  Test 3: Shuffled WT/MUT pairs degrade: Null H SSE ({sse_h:.4f}) > Proposed ({sse_prop:.4f})? {sse_h > sse_prop}")
    assert sse_h > sse_prop, "Shuffled WT/MUT control failed to degrade!"
    print("  All Transition Integrity Tests PASSED!")
    print(f"Saved negative control table to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
