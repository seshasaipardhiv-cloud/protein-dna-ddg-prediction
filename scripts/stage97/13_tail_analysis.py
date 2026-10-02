#!/usr/bin/env python3
"""
STAGE 97 - SCRIPT 13: EXTREME-TAIL RESIDUAL ANALYSIS
Author: Antigravity AI
Date: October 2026

Mission:
Analyze residual error behavior across 4 error magnitude tiers on Development cohort:
  Tier 1: Small Errors (|e| < 1.0)
  Tier 2: Moderate Errors (1.0 <= |e| < 2.0)
  Tier 3: Large Errors (2.0 <= |e| < 3.0)
  Tier 4: Extreme Errors (|e| >= 3.0)
Determines whether Stage 97 improves the tail without degrading the normal population.

Output:
  - results/stage97/STAGE97_TAIL_ANALYSIS.csv
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 97 - STEP 13: EXTREME-TAIL RESIDUAL ANALYSIS")
    print("=" * 80)
    
    oof_path = "results/stage97/STAGE97_OOF_PREDICTIONS.csv"
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    df_oof = pd.read_csv(oof_path)
    
    abs_res = np.abs(df_oof["y_true"] - df_oof["y_stage76"])
    
    bins = [0.0, 1.0, 2.0, 3.0, np.inf]
    labels = ["Tier 1: |e| < 1.0", "Tier 2: 1.0 <= |e| < 2.0", "Tier 3: 2.0 <= |e| < 3.0", "Tier 4: |e| >= 3.0"]
    df_oof["tail_tier"] = pd.cut(abs_res, bins=bins, labels=labels, right=False)
    
    records = []
    
    # Overall
    n_tot = len(df_oof)
    sse_b_tot = float(np.sum((df_oof["y_true"] - df_oof["y_stage76"]) ** 2))
    sse_m_tot = float(np.sum((df_oof["y_true"] - df_oof["y_stage97"]) ** 2))
    records.append({
        "tier": "Overall Development Cohort",
        "n_mutations": n_tot,
        "pct_mutations": 100.0,
        "sse_stage76": sse_b_tot,
        "sse_stage97": sse_m_tot,
        "delta_sse": sse_m_tot - sse_b_tot,
        "rmse_stage76": float(np.sqrt(np.mean((df_oof["y_true"] - df_oof["y_stage76"]) ** 2))),
        "rmse_stage97": float(np.sqrt(np.mean((df_oof["y_true"] - df_oof["y_stage97"]) ** 2))),
        "mae_stage76": float(np.mean(abs_res)),
        "mae_stage97": float(np.mean(np.abs(df_oof["y_true"] - df_oof["y_stage97"])))
    })
    
    for lbl in labels:
        sub = df_oof[df_oof["tail_tier"] == lbl]
        n_sub = len(sub)
        if n_sub == 0:
            continue
        sb = float(np.sum((sub["y_true"] - sub["y_stage76"]) ** 2))
        sm = float(np.sum((sub["y_true"] - sub["y_stage97"]) ** 2))
        records.append({
            "tier": lbl,
            "n_mutations": n_sub,
            "pct_mutations": round(n_sub / n_tot * 100, 2),
            "sse_stage76": round(sb, 4),
            "sse_stage97": round(sm, 4),
            "delta_sse": round(sm - sb, 4),
            "rmse_stage76": round(float(np.sqrt(np.mean((sub["y_true"] - sub["y_stage76"]) ** 2))), 4),
            "rmse_stage97": round(float(np.sqrt(np.mean((sub["y_true"] - sub["y_stage97"]) ** 2))), 4),
            "mae_stage76": round(float(np.mean(np.abs(sub["y_true"] - sub["y_stage76"]))), 4),
            "mae_stage97": round(float(np.mean(np.abs(sub["y_true"] - sub["y_stage97"]))), 4)
        })
        
    df_tail = pd.DataFrame(records)
    print("\n[TAIL ANALYSIS RESULTS]")
    for _, r in df_tail.iterrows():
        print(f"  {r['tier']:28s} | N={r['n_mutations']:4d} ({r['pct_mutations']:5.1f}%) | Delta SSE: {r['delta_sse']:+7.4f} | MAE: {r['mae_stage97']:.4f} (S76: {r['mae_stage76']:.4f})")
        
    out_csv = "results/stage97/STAGE97_TAIL_ANALYSIS.csv"
    df_tail.to_csv(out_csv, index=False)
    print(f"\nTail analysis exported to: {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
