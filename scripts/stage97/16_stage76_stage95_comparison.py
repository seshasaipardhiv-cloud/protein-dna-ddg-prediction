#!/usr/bin/env python3
"""
STAGE 97 - SCRIPT 16: STAGE 76 / 93 / 95 / 96 / 97 DEVELOPMENT BENCHMARK COMPARISON
Author: Antigravity AI
Date: October 2026

Mission:
Generate the official multi-stage development cohort comparison table:
  - Stage 76 (Baseline Frozen Prior)
  - Stage 93 (Mechanism Identification)
  - Stage 95 (Transferability Gating)
  - Stage 96 (Conformer-Invariant CORAL Representation)
  - Stage 97 (Signed Thermodynamic State Graph with Hydration & DNA Flexibility)

Output:
  - results/stage97/STAGE97_STAGE76_STAGE95_COMPARISON.csv
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, binomtest

def main():
    print("=" * 80)
    print("STAGE 97 - STEP 16: STAGE 76 / 93 / 95 / 96 / 97 DEVELOPMENT COMPARISON")
    print("=" * 80)
    
    # 1. Load predictions from previous stages
    df_s94 = pd.read_parquet("results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet")
    df_s95 = pd.read_csv("results/stage95/STAGE95_OOF_PREDICTIONS.csv")
    df_s96 = pd.read_csv("results/stage96/STAGE96_OOF_PREDICTIONS.csv")
    df_s97 = pd.read_csv("results/stage97/STAGE97_OOF_PREDICTIONS.csv")
    
    y_true = df_s97["y_true"].values
    y_s76 = df_s97["y_stage76"].values
    complexes = df_s97["complex_id"].values
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    
    # Define models
    model_preds = {
        "Stage 76": y_s76,
        "Stage 93": y_s76 + df_s95["c_candidate"].values,
        "Stage 95": df_s95["y_stage95"].values,
        "Stage 96": df_s96["y_stage96"].values,
        "Stage 97": df_s97["y_stage97"].values
    }
    
    records = []
    print("\n[HISTORICAL & PROPOSED STAGE COMPARISON (DEVELOPMENT OOF)]")
    for name, pred in model_preds.items():
        res = y_true - pred
        sse = float(np.sum(res ** 2))
        delta_sse = sse - float(np.sum((y_true - y_s76) ** 2))
        r2 = 1.0 - (sse / sst)
        rmse = float(np.sqrt(np.mean(res ** 2)))
        mae = float(np.mean(np.abs(res)))
        pr, _ = pearsonr(y_true, pred)
        sr, _ = spearmanr(y_true, pred)
        
        # Complex wins/losses vs Stage 76
        wins, losses, ties = 0, 0, 0
        df_tmp = pd.DataFrame({"complex_id": complexes, "y_true": y_true, "base": y_s76, "model": pred})
        for _, grp in df_tmp.groupby("complex_id"):
            sb = np.sum((grp["y_true"] - grp["base"]) ** 2)
            sm = np.sum((grp["y_true"] - grp["model"]) ** 2)
            diff = sm - sb
            if diff < -1e-4:
                wins += 1
            elif diff > 1e-4:
                losses += 1
            else:
                ties += 1
                
        records.append({
            "stage": name,
            "sse": round(sse, 4),
            "delta_sse_vs_s76": round(delta_sse, 4),
            "r2": round(r2, 6),
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "pearson_r": round(float(pr), 4),
            "spearman_rho": round(float(sr), 4),
            "complex_wins": wins,
            "complex_losses": losses,
            "complex_ties": ties
        })
        print(f"  {name:10s} | SSE: {sse:9.4f} | Delta: {delta_sse:+7.4f} | R2: {r2:.6f} | RMSE: {rmse:.4f} | MAE: {mae:.4f} | W/L/T: {wins:3d}/{losses:3d}/{ties:2d}")
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage97/STAGE97_STAGE76_STAGE95_COMPARISON.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nStage comparison saved to: {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
