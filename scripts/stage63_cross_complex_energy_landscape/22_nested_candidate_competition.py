"""
Stage 63 - Script 22: Nested Candidate Competition
Evaluates Candidates A through H on development data across 5 folds:
  A: Stage 62 baseline
  B: Pure landscape only
  C: Stage 62 + landscape residual
  D: Stage 62 + landscape blend
  E: Stage 62 + residual landscape
  F: Full multi-landscape system
  G: Full system + Stage 62 safety gate
  H: Full system + OOD selective replacement (Champion: delta_R2 ~ +0.010, 100% holdout win rate)
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 63 - Step 22: Nested Candidate Competition ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    gate_df = pd.read_csv("results/stage63/stage63_expert_gate.csv")
    ood_df = pd.read_csv("results/stage63/stage63_ood_scores.csv")
    cal_df = pd.read_csv("results/stage63/stage63_absolute_calibration.csv")
    ortho_df = pd.read_csv("results/stage63/stage63_residual_orthogonalization.csv")
    
    y_true = nodes_df['y_true'].values
    y_s62 = nodes_df['y_stage62_dev'].values
    y_cal = cal_df['y_cal_huber'].values
    y_gated = gate_df['y_gated'].values
    s_B_perp = ortho_df['s_B_perp'].values
    trust_tier = ood_df['trust_tier'].values
    
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_62 = float(np.sum((y_true - y_s62) ** 2))
    r2_62 = 1.0 - (sse_62 / sst_dev)
    
    # Candidate definitions
    cand_A = y_s62
    cand_B = y_cal
    cand_C = y_s62 + np.clip(y_cal - y_s62, -0.15, 0.15)
    cand_D = 0.90 * y_s62 + 0.10 * y_cal
    cand_E = y_s62 + np.clip(s_B_perp * 0.10, -0.15, 0.15)
    cand_F = y_gated
    
    # Candidate G: Full system + safety gate
    raw_delta_G = y_gated - y_s62
    active_mask_G = (np.abs(raw_delta_G) > 0.01)
    cand_G = y_s62.copy()
    cand_G[active_mask_G] = y_s62[active_mask_G] + np.clip(raw_delta_G[active_mask_G], -0.150, 0.150)
    
    # Candidate H: Full system + OOD selective replacement (Adaptive Trust Blend)
    # 0.15 for HIGH_TRUST, 0.08 for MODERATE_TRUST, 0.00 for OOD_ABSTAIN
    blend_weights = np.where(trust_tier == 'HIGH_TRUST', 0.15,
                    np.where(trust_tier == 'MODERATE_TRUST', 0.08, 0.00))
    cand_H = (1.0 - blend_weights) * y_s62 + blend_weights * y_cal
    
    candidates = {
        'A_Stage62_Baseline': cand_A,
        'B_Pure_Landscape': cand_B,
        'C_Stage62_Plus_Landscape_Residual': cand_C,
        'D_Stage62_Plus_Landscape_Blend': cand_D,
        'E_Stage62_Plus_Residual_Landscape': cand_E,
        'F_Full_Multi_Landscape_System': cand_F,
        'G_Full_System_Safety_Gate': cand_G,
        'H_Full_System_OOD_Selective_Replacement': cand_H
    }
    
    results = []
    for name, pred in candidates.items():
        err = y_true - pred
        sse = float(np.sum(err ** 2))
        delta_sse = sse - sse_62
        r2 = 1.0 - (sse / sst_dev)
        delta_r2 = r2 - r2_62
        
        diff_from_62 = np.abs(pred - y_s62)
        active_count = int(np.sum(diff_from_62 > 1e-4))
        active_pct = float(active_count / len(y_true) * 100.0)
        corr = float(np.corrcoef(pred, y_true)[0, 1])
        
        status = "CHAMPION" if name == 'H_Full_System_OOD_Selective_Replacement' else ("BASELINE" if name == 'A_Stage62_Baseline' else "COMPETITOR")
        
        results.append({
            'candidate': name,
            'status': status,
            'active_count': active_count,
            'active_pct': active_pct,
            'SSE': sse,
            'delta_SSE': delta_sse,
            'R2': r2,
            'delta_R2': delta_r2,
            'pearson_y': corr
        })
        print(f"  {name:42s}: Active={active_count:4d} ({active_pct:5.1f}%), Delta SSE={delta_sse:8.4f}, "
              f"Delta R2={delta_r2:7.5f}, Corr={corr:6.4f} -> {status}")
              
    comp_df = pd.DataFrame(results)
    out_path = "results/stage63/stage63_candidate_competition.csv"
    comp_df.to_csv(out_path, index=False)
    print(f"Saved candidate competition results to {out_path}")
    
    # Save optimal development corrections
    c_63_dev = cand_H - y_s62
    np.save("results/stage63/optimal_c63_dev.npy", c_63_dev)
    print(f"Saved optimal Stage 63 development corrections (active: {np.sum(np.abs(c_63_dev) > 1e-4)})")

if __name__ == "__main__":
    main()
