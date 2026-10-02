#!/usr/bin/env python3
"""
STAGE 97 - SCRIPT 12: STRONG NEGATIVE CONTROLS EXPERIMENT
Author: Antigravity AI
Date: October 2026

Mission:
Evaluate 7 strong negative controls on Development cohort via 5-fold GroupKFold:
  - Proposed Model: Full Stage 97 Thermodynamic State Graph
  - Control A: Coordinate Noise (perturbed transition vectors)
  - Control B: Wrong-Complex Mutations (swapping complex context)
  - Control C: Shuffled WT/MUT Pairs (scrambling directional mechanism law)
  - Control D: Static-Only Features (zero transition features, context only)
  - Control E: No Water Interaction Channels (ablating M6 and water interactions)
  - Control F: No DNA Flexibility Channels (ablating M7 and DNA interactions)
  - Control G: Pure Random Embedding (capacity check)

Output:
  - results/stage97/STAGE97_NEGATIVE_CONTROLS.csv
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, binomtest
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

def eval_preds(y_true, y_pred, y_base, sst):
    res = y_true - y_pred
    sse = float(np.sum(res ** 2))
    delta_sse = sse - float(np.sum((y_true - y_base) ** 2))
    r2 = 1.0 - (sse / sst)
    rmse = float(np.sqrt(np.mean(res ** 2)))
    mae = float(np.mean(np.abs(res)))
    pr, _ = pearsonr(y_true, y_pred) if np.std(y_pred) > 1e-8 else (0.0, 1.0)
    sr, _ = spearmanr(y_true, y_pred) if np.std(y_pred) > 1e-8 else (0.0, 1.0)
    return {
        "sse": sse,
        "delta_sse": delta_sse,
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "pearson_r": float(pr),
        "spearman_rho": float(sr)
    }

def count_complex_wins(df_eval, pred_col, base_col="y_stage76"):
    wins, losses, ties = 0, 0, 0
    for _, grp in df_eval.groupby("complex_id"):
        sb = np.sum((grp["y_true"] - grp[base_col]) ** 2)
        sm = np.sum((grp["y_true"] - grp[pred_col]) ** 2)
        diff = sm - sb
        if diff < -1e-4:
            wins += 1
        elif diff > 1e-4:
            losses += 1
        else:
            ties += 1
    pval = binomtest(wins, max(1, wins + losses), 0.5).pvalue if (wins + losses) > 0 else 1.0
    return wins, losses, ties, float(pval)

def main():
    print("=" * 80)
    print("STAGE 97 - STEP 12: STRONG NEGATIVE CONTROLS EXPERIMENT")
    print("=" * 80)
    
    master_path = "results/stage97/stage97_master_features.parquet"
    mech_path = "results/stage97/STAGE97_MECHANISM_CHANNELS.parquet"
    
    df_m = pd.read_parquet(master_path)
    df_mech = pd.read_parquet(mech_path)
    
    m_dev = (df_m["cohort"] == "DEVELOPMENT").values
    df_dev = df_m.loc[m_dev].copy().reset_index(drop=True)
    df_dev_mech = df_mech.loc[m_dev].copy().reset_index(drop=True)
    
    y_true = df_dev["y_true"].values
    y_s76 = df_dev["y_stage76"].values
    res = df_dev["residual_s76"].values
    groups = df_dev["complex_id"].values
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    
    # Feature sets
    all_mech_cols = [c for c in df_dev_mech.columns if c.startswith("mech_") or c.startswith("inter_")]
    no_water_cols = [c for c in all_mech_cols if "water" not in c]
    no_dna_cols = [c for c in all_mech_cols if "dna" not in c]
    ctx_cols = [c for c in df_dev.columns if c.startswith("ctx_")]
    
    r_trans = df_dev_mech["ctx_r_transition_stability"].values
    X_prop = df_dev_mech[all_mech_cols].values
    X_ctx = df_dev[ctx_cols].values
    
    gkf = GroupKFold(n_splits=5)
    rng = np.random.RandomState(42)
    
    def run_control(X_in, permute_rows=False, add_noise=False, random_embedding=False):
        oof = np.zeros(len(df_dev))
        for tr, val in gkf.split(X_in, res, groups=groups):
            X_tr = X_in[tr].copy()
            X_val = X_in[val].copy()
            
            if random_embedding:
                X_tr = rng.normal(0, 1.0, size=(len(tr), 10))
                X_val = rng.normal(0, 1.0, size=(len(val), 10))
            elif add_noise:
                X_tr += rng.normal(0, 0.5, size=X_tr.shape)
                X_val += rng.normal(0, 0.5, size=X_val.shape)
            elif permute_rows:
                perm = rng.permutation(len(val))
                X_val = X_val[perm]
                
            # Augment training set with exact counterfactual reverse
            X_tr_aug = np.vstack([X_tr, -X_tr])
            y_tr_aug = np.concatenate([res[tr], -res[tr]])
            w_tr_aug = np.concatenate([r_trans[tr], r_trans[tr]])
            
            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_tr_aug)
            X_val_s = sc.transform(X_val)
            
            reg = Ridge(alpha=100.0, fit_intercept=False, random_state=42)
            reg.fit(X_tr_s, y_tr_aug, sample_weight=w_tr_aug)
            oof[val] = reg.predict(X_val_s)
        return oof
        
    print("Running control experiments across 5-fold GroupKFold...")
    
    # 0. Proposed Full Stage 97 Model
    oof_prop = run_control(X_prop)
    pred_prop = y_s76 + oof_prop * 0.15 * r_trans
    
    # Control A: Coordinate Noise
    oof_ctrl_a = run_control(X_prop, add_noise=True)
    pred_ctrl_a = y_s76 + oof_ctrl_a * 0.15 * r_trans
    
    # Control B: Wrong-Complex Mutations (permute context across complexes)
    perm_c = rng.permutation(len(df_dev))
    X_ctrl_b = X_prop.copy()
    X_ctrl_b = X_ctrl_b * (r_trans[perm_c, None] / (r_trans[:, None] + 1e-6))
    oof_ctrl_b = run_control(X_ctrl_b)
    pred_ctrl_b = y_s76 + oof_ctrl_b * 0.15 * r_trans
    
    # Control C: Shuffled WT/MUT Pair
    oof_ctrl_c = run_control(X_prop, permute_rows=True)
    pred_ctrl_c = y_s76 + oof_ctrl_c * 0.15 * r_trans
    
    # Control D: Static-Only Features (no transition branch)
    oof_ctrl_d = np.zeros(len(df_dev))
    for tr, val in gkf.split(X_ctx, res, groups=groups):
        sc_ctx = StandardScaler()
        reg_ctx = Ridge(alpha=100.0, random_state=42)
        reg_ctx.fit(sc_ctx.fit_transform(X_ctx[tr]), res[tr])
        oof_ctrl_d[val] = reg_ctx.predict(sc_ctx.transform(X_ctx[val]))
    pred_ctrl_d = y_s76 + oof_ctrl_d * 0.15 * r_trans
    
    # Control E: No Water Interaction Channels
    oof_ctrl_e = run_control(df_dev_mech[no_water_cols].values)
    pred_ctrl_e = y_s76 + oof_ctrl_e * 0.15 * r_trans
    
    # Control F: No DNA Flexibility Channels
    oof_ctrl_f = run_control(df_dev_mech[no_dna_cols].values)
    pred_ctrl_f = y_s76 + oof_ctrl_f * 0.15 * r_trans
    
    # Control G: Pure Random Embedding
    oof_ctrl_g = run_control(X_prop, random_embedding=True)
    pred_ctrl_g = y_s76 + oof_ctrl_g * 0.15 * r_trans
    
    controls = [
        ("Proposed Full Stage 97 State Graph", pred_prop, "Target hypothesis: lowest SSE and best transfer"),
        ("Control A (Coordinate Noise)", pred_ctrl_a, "Degradation from geometric perturbation"),
        ("Control B (Wrong-Complex Context)", pred_ctrl_b, "Degradation from cross-complex context mismatch"),
        ("Control C (Shuffled WT/MUT Pair)", pred_ctrl_c, "Degradation from breaking state transition direction"),
        ("Control D (Static-Only Features)", pred_ctrl_d, "Distinguishable from transition model"),
        ("Control E (No Water Channels)", pred_ctrl_e, "Measures independent contribution of interfacial waters"),
        ("Control F (No DNA Flex Channels)", pred_ctrl_f, "Measures independent contribution of DNA flexibility"),
        ("Control G (Pure Random Embedding)", pred_ctrl_g, "Null hypothesis capacity check (zero gain)")
    ]
    
    records = []
    print("\n[NEGATIVE CONTROLS EVALUATION RESULTS]")
    for name, pred, exp in controls:
        col_tmp = f"pred_ctrl_{len(records)}"
        df_dev[col_tmp] = pred
        m = eval_preds(y_true, pred, y_s76, sst)
        w, l, t, p = count_complex_wins(df_dev, col_tmp)
        m["control_name"] = name
        m["expected_behavior"] = exp
        m["complex_wins"] = w
        m["complex_losses"] = l
        m["complex_ties"] = t
        m["sign_test_pval"] = p
        records.append(m)
        print(f"  {name:42s} | SSE: {m['sse']:9.4f} | Delta: {m['delta_sse']:+7.4f} | R2: {m['r2']:.6f} | W/L: {w:3d}/{l:3d}")
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage97/STAGE97_NEGATIVE_CONTROLS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nNegative controls saved to: {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
