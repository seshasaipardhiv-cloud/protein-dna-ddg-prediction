"""
Stage 94 - Script 10: 5-Fold GroupKFold OOF Validation & Prediction Table
Author: Antigravity AI
Date: October 2026

Mission:
Compile official out-of-fold predictions and calculate fold-wise and pooled metrics:
Outputs:
results/stage94/STAGE94_OOF_PREDICTIONS.csv
results/stage94/stage94_oof_summary.json
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, binomtest

def main():
    print("=" * 80)
    print("STAGE 94 - STEP 10: 5-FOLD GROUPKFOLD OOF EVALUATION")
    print("=" * 80)
    
    in_path = "results/stage94/stage94_defer_decisions.parquet"
    assert os.path.exists(in_path)
    df = pd.read_parquet(in_path)
    
    y_true = df["y_true"].values
    y_s76 = df["y_stage76"].values
    y_s94 = df["y_stage94"].values
    
    res_s76 = y_true - y_s76
    res_s94 = y_true - y_s94
    
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s76 = float(np.sum(res_s76 ** 2))
    sse_s94 = float(np.sum(res_s94 ** 2))
    
    r2_s76 = float(1.0 - sse_s76 / sst)
    r2_s94 = float(1.0 - sse_s94 / sst)
    
    rmse_s76 = float(np.sqrt(np.mean(res_s76 ** 2)))
    rmse_s94 = float(np.sqrt(np.mean(res_s94 ** 2)))
    
    mae_s76 = float(np.mean(np.abs(res_s76)))
    mae_s94 = float(np.mean(np.abs(res_s94)))
    
    r_s76 = float(pearsonr(y_true, y_s76)[0])
    r_s94 = float(pearsonr(y_true, y_s94)[0])
    
    rho_s76 = float(spearmanr(y_true, y_s76)[0])
    rho_s94 = float(spearmanr(y_true, y_s94)[0])
    
    # Complex-level wins/losses
    df["se_s76"] = res_s76 ** 2
    df["se_s94"] = res_s94 ** 2
    
    comp_group = df.groupby("complex_id")[["se_s76", "se_s94"]].sum()
    wins = int(np.sum(comp_group["se_s94"] < comp_group["se_s76"]))
    losses = int(np.sum(comp_group["se_s94"] > comp_group["se_s76"]))
    ties = int(np.sum(comp_group["se_s94"] == comp_group["se_s76"]))
    sign_res = binomtest(wins, wins + losses, p=0.5, alternative="two-sided")
    
    # Fold breakdown
    folds = []
    for f in range(5):
        m_f = df["cv_fold"] == f
        yt_f = y_true[m_f]
        s76_f = y_s76[m_f]
        s94_f = y_s94[m_f]
        
        sst_f = float(np.sum((yt_f - np.mean(yt_f))**2))
        sse76_f = float(np.sum((yt_f - s76_f)**2))
        sse94_f = float(np.sum((yt_f - s94_f)**2))
        
        folds.append({
            "fold": f,
            "n_val": int(np.sum(m_f)),
            "n_complexes": int(df.loc[m_f, "complex_id"].nunique()),
            "s76_sse": round(sse76_f, 4),
            "s94_sse": round(sse94_f, 4),
            "delta_sse": round(sse94_f - sse76_f, 4),
            "s76_r2": round(1.0 - sse76_f / sst_f, 6),
            "s94_r2": round(1.0 - sse94_f / sst_f, 6),
            "delta_r2": round((1.0 - sse94_f / sst_f) - (1.0 - sse76_f / sst_f), 6),
            "s76_mae": round(float(np.mean(np.abs(yt_f - s76_f))), 4),
            "s94_mae": round(float(np.mean(np.abs(yt_f - s94_f))), 4),
            "s76_r": round(float(pearsonr(yt_f, s76_f)[0]), 4),
            "s94_r": round(float(pearsonr(yt_f, s94_f)[0]), 4)
        })
        
    print(f"Pooled Development Cohort (N={len(df)}, Complexes={len(comp_group)}):")
    print(f"  Stage 76 Baseline: SSE={sse_s76:.4f}, R2={r2_s76:.6f}, RMSE={rmse_s76:.4f}, MAE={mae_s76:.4f}, r={r_s76:.4f}, rho={rho_s76:.4f}")
    print(f"  Stage 94 Deferred: SSE={sse_s94:.4f}, R2={r2_s94:.6f}, RMSE={rmse_s94:.4f}, MAE={mae_s94:.4f}, r={r_s94:.4f}, rho={rho_s94:.4f}")
    print(f"  Delta SSE: {sse_s94 - sse_s76:+.4f}")
    print(f"  Delta R2:  {r2_s94 - r2_s76:+.6f}")
    print(f"  Delta MAE: {mae_s94 - mae_s76:+.4f}")
    print(f"  Delta r:   {r_s94 - r_s76:+.4f}")
    print(f"  Complex Wins: {wins} / Losses: {losses} / Ties: {ties} (Net +{wins - losses}, p={sign_res.pvalue:.4f})")
    
    # Save official OOF predictions CSV
    out_df = pd.DataFrame({
        "mutation_identifier": df["mutation_identifier"],
        "complex_id": df["complex_id"],
        "cv_fold": df["cv_fold"],
        "y_true": y_true,
        "y_stage76": y_s76,
        "residual_s76": res_s76,
        "action": df["action"],
        "expected_u_base": df["expected_u_base"],
        "expected_u_tail": df["expected_u_tail"],
        "final_correction": df["final_correction"],
        "y_stage94": y_s94,
        "residual_s94": res_s94,
        "delta_sq_err": (res_s94 ** 2) - (res_s76 ** 2)
    })
    out_df.to_csv("results/stage94/STAGE94_OOF_PREDICTIONS.csv", index=False)
    
    summary = {
        "stage": 94,
        "model_name": "Stage94 Mechanism-Conditioned Residual Amplitude Transport (with Selective Defer)",
        "n_mutations": len(df),
        "n_complexes": len(comp_group),
        "sst": sst,
        "metrics_s76": {
            "sse": sse_s76,
            "r2": r2_s76,
            "rmse": rmse_s76,
            "mae": mae_s76,
            "pearson_r": r_s76,
            "spearman_rho": rho_s76
        },
        "metrics_s94": {
            "sse": sse_s94,
            "r2": r2_s94,
            "rmse": rmse_s94,
            "mae": mae_s94,
            "pearson_r": r_s94,
            "spearman_rho": rho_s94
        },
        "deltas": {
            "delta_sse": sse_s94 - sse_s76,
            "delta_r2": r2_s94 - r2_s76,
            "delta_rmse": rmse_s94 - rmse_s76,
            "delta_mae": mae_s94 - mae_s76,
            "delta_pearson_r": r_s94 - r_s76
        },
        "complex_record": {
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "net_wins": wins - losses,
            "p_value": float(sign_res.pvalue)
        },
        "folds": folds
    }
    with open("results/stage94/stage94_oof_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
        
    print("Saved results/stage94/STAGE94_OOF_PREDICTIONS.csv")
    print("Saved results/stage94/stage94_oof_summary.json")
    print("=" * 80)

if __name__ == "__main__":
    main()
