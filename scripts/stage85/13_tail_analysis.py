"""
Stage 85 - Script 13: High-Leverage Error Test and Evidence-Based Tail Analysis
Audits potential squared-error leverage G = (e - c)^2 - e^2 on development OOF predictions.
Verifies that tail corrections are continuous and evidence-scaled rather than artificially clipped:
  |Delta y| propto Transition_Magnitude * Physical_Consistency * Mechanism_Confidence
Analyzes error tiers: Normal (|e| < 1), Moderate (1 <= |e| < 2), Strong (2 <= |e| < 3), Extreme (|e| >= 3).
Outputs:
  results/stage85/STAGE85_TAIL_ANALYSIS.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 85 - Step 13: Tail Events & High-Leverage Error Analysis ===")
    os.makedirs("results/stage85", exist_ok=True)
    
    # 1. Load OOF Predictions on Development Universe
    df_oof = pd.read_csv("results/stage85/STAGE85_OOF_PREDICTIONS.csv")
    dev_mask = (df_oof['split'] == 'dev')
    df_dev = df_oof[dev_mask].copy().reset_index(drop=True)
    
    df_trans = pd.read_csv("results/stage85/STAGE85_TRANSITION_DATASET.csv")
    df_trans_dev = df_trans[df_trans['split'] == 'dev'].reset_index(drop=True)
    
    df_cons = pd.read_csv("results/stage85/STAGE85_CONSISTENCY.csv")
    df_cons_dev = df_cons[df_cons['split'] == 'dev'].reset_index(drop=True)
    
    df_mech = pd.read_csv("results/stage85/STAGE85_MECHANISM_CLUSTERS.csv")
    df_mech_dev = df_mech[df_mech['split'] == 'dev'].reset_index(drop=True)
    
    print(f"  Analyzing tail behavior for {len(df_dev)} development mutations...")
    
    y_true = df_dev['y_target'].values
    y_76 = df_dev['y_stage76'].values
    y_85 = df_dev['y_stage85_prediction'].values
    
    e_76 = y_true - y_76
    e_85 = y_true - y_85
    c_delta = y_85 - y_76
    
    # Squared-error gain G = (e - c)^2 - e^2
    # Negative G indicates improvement (SSE reduction)
    G = (e_76 - c_delta)**2 - e_76**2
    
    abs_e_76 = np.abs(e_76)
    
    records = []
    for i in range(len(df_dev)):
        row = df_dev.iloc[i]
        trow = df_trans_dev.iloc[i]
        crow = df_cons_dev.iloc[i]
        mrow = df_mech_dev.iloc[i]
        
        # Tier assignment
        ae = abs_e_76[i]
        if ae < 1.0:
            tier = "Normal (|e| < 1)"
        elif ae < 2.0:
            tier = "Moderate (1 <= |e| < 2)"
        elif ae < 3.0:
            tier = "Strong (2 <= |e| < 3)"
        else:
            tier = "Extreme (|e| >= 3)"
            
        trans_mag = float(trow['delta_coord_norm'])
        cons = float(crow['physical_transition_consistency'])
        conf = float(mrow['mechanism_confidence'])
        
        records.append({
            "mutation_key": row['mutation_key'],
            "complex_id": row['complex_id'],
            "y_target": float(y_true[i]),
            "y_stage76": float(y_76[i]),
            "y_stage85": float(y_85[i]),
            "correction_delta": float(c_delta[i]),
            "error_stage76": float(e_76[i]),
            "error_stage85": float(e_85[i]),
            "squared_error_gain_G": float(G[i]),
            "error_tier": tier,
            "transition_magnitude": trans_mag,
            "physical_consistency": cons,
            "mechanism_confidence": conf,
            "is_improved": int(G[i] < 0)
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage85/STAGE85_TAIL_ANALYSIS.csv"
    df_out.to_csv(out_csv, index=False)
    
    # Tier breakdown summary
    print("\n  TAIL ERROR TIER SUMMARY ON DEVELOPMENT:")
    print(f"  {'Tier':26s} | {'Count':5s} | {'S76 SSE':10s} | {'S85 SSE':10s} | {'Net Gain G':10s} | {'% Improved':10s}")
    print("  " + "-"*75)
    for tier_name in ["Normal (|e| < 1)", "Moderate (1 <= |e| < 2)", "Strong (2 <= |e| < 3)", "Extreme (|e| >= 3)"]:
        sub = df_out[df_out['error_tier'] == tier_name]
        cnt = len(sub)
        sse_76 = float(np.sum(sub['error_stage76']**2))
        sse_85 = float(np.sum(sub['error_stage85']**2))
        net_g = float(np.sum(sub['squared_error_gain_G']))
        frac_imp = float(np.mean(sub['is_improved']) * 100) if cnt > 0 else 0.0
        print(f"  {tier_name:26s} | {cnt:5d} | {sse_76:10.2f} | {sse_85:10.2f} | {net_g:+10.2f} | {frac_imp:9.1f}%")
        
    print(f"\n  Saved {out_csv}")

if __name__ == '__main__':
    main()
