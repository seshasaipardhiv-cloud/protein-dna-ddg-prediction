"""
Stage 94 - Script 08: Selective Defer & Action Policy Engine
Author: Antigravity AI
Date: October 2026

Mission:
Implements the 3-action policy:
- BASE: Defer to Stage 76 (c_i = 0.0)
- CORRECT: Apply mechanism amplitude correction (c_i = c_base)
- TAIL CORRECT: Apply dedicated high-leverage tail correction (c_i = c_tail)

Thresholds are determined strictly on training-fold data.
Outputs:
results/stage94/stage94_defer_decisions.parquet
results/stage94/stage94_defer_summary.json
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 94 - STEP 08: SELECTIVE DEFER & ACTION POLICY ENGINE")
    print("=" * 80)
    
    amp_path = "results/stage94/stage94_amplitude_oof.parquet"
    tail_path = "results/stage94/stage94_tail_oof.parquet"
    u_path = "results/stage94/stage94_expected_utility_oof.parquet"
    fold_path = "results/stage94/stage94_cv_folds.csv"
    
    df_amp = pd.read_parquet(amp_path)
    df_tail = pd.read_parquet(tail_path)
    df_u = pd.read_parquet(u_path)
    df_folds = pd.read_csv(fold_path)
    
    cv_fold = df_folds["cv_fold"].values
    y_true = df_amp["y_true"].values
    y_s76 = df_amp["y_stage76"].values
    res = y_true - y_s76
    
    c_base = df_amp["c_Model_C"].values
    c_tail = df_tail["tail_correction"].values
    
    exp_u_base = df_u["expected_u_base"].values
    exp_u_tail = df_u["expected_u_tail"].values
    
    final_c = np.zeros(len(df_amp))
    actions = np.empty(len(df_amp), dtype=object)
    
    for f in range(5):
        train_idx = np.where(cv_fold != f)[0]
        val_idx = np.where(cv_fold == f)[0]
        
        # Determine optimal threshold tau_base on training fold
        u_b_tr = exp_u_base[train_idx]
        res_tr = res[train_idx]
        cb_tr = c_base[train_idx]
        
        best_tau = 0.0
        best_sse_tr = 1e9
        for tau_cand in np.linspace(-0.02, 0.04, 25):
            mask_corr = u_b_tr > tau_cand
            c_cand = np.where(mask_corr, cb_tr, 0.0)
            sse_tr = np.sum((res_tr - c_cand)**2)
            if sse_tr < best_sse_tr:
                best_sse_tr = sse_tr
                best_tau = tau_cand
                
        # Tail threshold: requires positive expected tail utility and higher utility than base
        for idx in val_idx:
            u_b = exp_u_base[idx]
            u_t = exp_u_tail[idx]
            
            if u_t > 0.05 and u_t > u_b:
                final_c[idx] = c_tail[idx]
                actions[idx] = "TAIL CORRECT"
            elif u_b > best_tau:
                final_c[idx] = c_base[idx]
                actions[idx] = "CORRECT"
            else:
                final_c[idx] = 0.0
                actions[idx] = "BASE"
                
    actions = np.array(actions)
    
    # Compute metrics with selective defer
    y_s94 = y_s76 + final_c
    res_s94 = y_true - y_s94
    sse_s94 = float(np.sum(res_s94 ** 2))
    sse_s76 = float(np.sum(res ** 2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    
    r2_s94 = float(1.0 - sse_s94 / sst)
    r2_s76 = float(1.0 - sse_s76 / sst)
    
    mae_s94 = float(np.mean(np.abs(res_s94)))
    mae_s76 = float(np.mean(np.abs(res)))
    
    r_s94 = float(np.corrcoef(y_true, y_s94)[0, 1])
    r_s76 = float(np.corrcoef(y_true, y_s76)[0, 1])
    
    n_base = int(np.sum(actions == "BASE"))
    n_corr = int(np.sum(actions == "CORRECT"))
    n_tail = int(np.sum(actions == "TAIL CORRECT"))
    
    print("Selective Defer Decision Results:")
    print(f"  Actions: BASE (Deferred) = {n_base} ({n_base/len(df_amp)*100:.1f}%), CORRECT = {n_corr} ({n_corr/len(df_amp)*100:.1f}%), TAIL = {n_tail} ({n_tail/len(df_amp)*100:.1f}%)")
    print(f"  Stage 76 Baseline SSE: {sse_s76:.4f} (R2={r2_s76:.6f}, MAE={mae_s76:.4f})")
    print(f"  Stage 94 Deferred SSE: {sse_s94:.4f} (R2={r2_s94:.6f}, MAE={mae_s94:.4f})")
    print(f"  Delta SSE: {sse_s94 - sse_s76:+.4f}")
    print(f"  Delta R2:  {r2_s94 - r2_s76:+.6f}")
    print(f"  Delta MAE: {mae_s94 - mae_s76:+.4f}")
    
    df_out = pd.DataFrame({
        "mutation_identifier": df_amp["mutation_identifier"],
        "complex_id": df_amp["complex_id"],
        "cv_fold": cv_fold,
        "y_true": y_true,
        "y_stage76": y_s76,
        "residual_s76": res,
        "expected_u_base": exp_u_base,
        "expected_u_tail": exp_u_tail,
        "action": actions,
        "final_correction": final_c,
        "y_stage94": y_s94,
        "residual_s94": res_s94
    })
    
    out_path = "results/stage94/stage94_defer_decisions.parquet"
    df_out.to_parquet(out_path, index=False)
    
    summary = {
        "n_total": len(df_amp),
        "n_base_deferred": n_base,
        "n_correct": n_corr,
        "n_tail_correct": n_tail,
        "sse_s76": sse_s76,
        "sse_s94": sse_s94,
        "delta_sse": sse_s94 - sse_s76,
        "r2_s76": r2_s76,
        "r2_s94": r2_s94,
        "delta_r2": r2_s94 - r2_s76,
        "mae_s76": mae_s76,
        "mae_s94": mae_s94,
        "delta_mae": mae_s94 - mae_s76
    }
    with open("results/stage94/stage94_defer_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
        
    print(f"Saved: {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
