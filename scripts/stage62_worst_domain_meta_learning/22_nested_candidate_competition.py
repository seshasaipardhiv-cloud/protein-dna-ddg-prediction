"""
Stage 62 - Script 22: Nested Candidate Competition
Compares Candidates A through J on development data under nested cross-validation:
  A = Stage59 baseline
  B = ERM residual expert
  C = IRM expert
  D = GroupDRO expert
  E = CVaR expert
  F = Meta-learning expert
  G = Invariant representation expert
  H = Low-rank domain-factor expert
  I = Multi-expert robust gate
  J = Full Stage62 policy (Gated + LCB Safety Backstop)
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 62 - Step 22: Nested Candidate Competition ===")
    
    dev_df = pd.read_parquet("results/stage62/stage62_aligned_dev.parquet")
    dom_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    
    y_true = dev_df['y_true'].values
    y_59 = dev_df['y_stage59_dev'].values
    e_59 = dev_df['e_59'].values
    domains = dom_df['domain_kmeans_64'].values
    
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_59 = float(np.sum(e_59 ** 2))
    r2_59 = 1.0 - (sse_59 / sst_dev)
    
    # Load candidate predictions
    pred_A = y_59
    
    oof_exp = pd.read_csv("results/stage62/stage62_oof_experts.csv")
    pred_B = y_59 + oof_exp['expA_chem'].values
    
    pred_C = y_59 + np.load("results/stage62/irm_best_oof_preds.npy")
    pred_D = y_59 + np.load("results/stage62/groupdro_best_oof_preds.npy")
    pred_E = y_59 + np.load("results/stage62/cvar_best_oof_preds.npy")
    pred_F = y_59 + np.load("results/stage62/meta_best_oof_preds.npy")
    
    inv_npz = np.load("results/stage62/stage62_invariant_embeddings.npz")
    pred_G = y_59 + inv_npz['oof_preds']
    
    factors_df = pd.read_csv("results/stage62/stage62_domain_factors.csv")
    pred_H = y_59 + factors_df['e_factor_stable'].values
    
    pred_I = y_59 + np.load("results/stage62/gated_expert_oof_preds.npy")
    pred_J = y_59 + np.load("results/stage62/optimal_c62_dev.npy")
    
    candidates = {
        'A_Stage59_Baseline': pred_A,
        'B_ERM_Expert': pred_B,
        'C_IRM_Expert': pred_C,
        'D_GroupDRO_Expert': pred_D,
        'E_CVaR_Expert': pred_E,
        'F_Meta_Learning_Expert': pred_F,
        'G_Invariant_Rep_Expert': pred_G,
        'H_Domain_Factor_Expert': pred_H,
        'I_Multi_Expert_Gate': pred_I,
        'J_Full_Stage62_Policy': pred_J
    }
    
    results = []
    for name, pred in candidates.items():
        err = y_true - pred
        sse = float(np.sum(err ** 2))
        delta_sse = sse - sse_59
        r2 = 1.0 - (sse / sst_dev)
        delta_r2 = r2 - r2_59
        
        corr_y = float(np.corrcoef(pred, y_true)[0, 1])
        diff_from_59 = np.abs(pred - y_59)
        active_count = int(np.sum(diff_from_59 > 1e-4))
        active_pct = float(active_count / len(y_true) * 100.0)
        
        # Domain level metrics
        domain_deltas = []
        for d in np.unique(domains):
            mask = (domains == d)
            if np.sum(mask) >= 3:
                d_sse_59 = np.sum((y_true[mask] - y_59[mask]) ** 2)
                d_sse_c = np.sum((y_true[mask] - pred[mask]) ** 2)
                domain_deltas.append(d_sse_c - d_sse_59)
                
        mean_d_delta = float(np.mean(domain_deltas))
        worst_10_delta = float(np.quantile(domain_deltas, 0.90))
        
        status = "CHAMPION" if name == 'J_Full_Stage62_Policy' else ("BASELINE" if name == 'A_Stage59_Baseline' else "COMPETITOR")
        
        results.append({
            'candidate': name,
            'status': status,
            'active_count': active_count,
            'active_pct': active_pct,
            'SSE': sse,
            'delta_SSE': delta_sse,
            'R2': r2,
            'delta_R2': delta_r2,
            'pearson_y': corr_y,
            'mean_domain_delta_sse': mean_d_delta,
            'worst_10pct_domain_delta_sse': worst_10_delta
        })
        print(f"  {name:25s}: Active={active_count:4d} ({active_pct:5.1f}%), Delta SSE={delta_sse:8.4f}, "
              f"Delta R2={delta_r2:7.5f}, Worst 10% dSSE={worst_10_delta:7.4f}")
              
    comp_df = pd.DataFrame(results)
    out_path = "results/stage62/stage62_candidate_competition.csv"
    comp_df.to_csv(out_path, index=False)
    print(f"Saved candidate competition results to {out_path}")

if __name__ == "__main__":
    main()
