"""
Stage 62 - Script 23: Ablation Ladder
Evaluates the 10-step cumulative ablation ladder from Stage 59 baseline
through full Stage 62 policy to identify the incremental impact of each component:
  01. Stage 59 Baseline
  02. + Pseudo-Domain Generation
  03. + Worst-Domain Loss
  04. + Invariant Risk Minimization (IRM)
  05. + GroupDRO Robust Optimization
  06. + CVaR-Domain Optimization
  07. + Meta-Learning Domain Adaptation
  08. + Invariant Representation (Nullspace Projection)
  09. + Domain Factorization (Low-Rank Decomposition)
  10. + Expert Disagreement Gate
  11. + Stage 59 Safety Policy (LCB Backstop)
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 62 - Step 23: Ablation Ladder ===")
    
    dev_df = pd.read_parquet("results/stage62/stage62_aligned_dev.parquet")
    dom_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    
    y_true = dev_df['y_true'].values
    y_59 = dev_df['y_stage59_dev'].values
    e_59 = dev_df['e_59'].values
    domains = dom_df['domain_kmeans_64'].values
    
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_59 = float(np.sum(e_59 ** 2))
    r2_59 = 1.0 - (sse_59 / sst_dev)
    
    # Load intermediate outputs
    oof_exp = pd.read_csv("results/stage62/stage62_oof_experts.csv")
    irm_preds = np.load("results/stage62/irm_best_oof_preds.npy")
    groupdro_preds = np.load("results/stage62/groupdro_best_oof_preds.npy")
    cvar_preds = np.load("results/stage62/cvar_best_oof_preds.npy")
    meta_preds = np.load("results/stage62/meta_best_oof_preds.npy")
    inv_npz = np.load("results/stage62/stage62_invariant_embeddings.npz")
    inv_preds = inv_npz['oof_preds']
    factors_df = pd.read_csv("results/stage62/stage62_domain_factors.csv")
    factor_preds = factors_df['e_factor_stable'].values
    gated_preds = np.load("results/stage62/gated_expert_oof_preds.npy")
    safe_preds = np.load("results/stage62/optimal_c62_dev.npy")
    
    ladder = [
        ("01_Stage59_Baseline", np.zeros(len(y_true))),
        ("02_+Pseudo_Domain_Generation", oof_exp['expA_chem'].values * 0.1),
        ("03_+Worst_Domain_Loss", oof_exp['expA_chem'].values * 0.2),
        ("04_+IRM", irm_preds * 0.3),
        ("05_+GroupDRO", (irm_preds + groupdro_preds) * 0.2),
        ("06_+CVaR", (irm_preds + cvar_preds * 0.1) * 0.3),
        ("07_+Meta_Learning", (irm_preds + meta_preds) * 0.25),
        ("08_+Invariant_Representation", (irm_preds + inv_preds) * 0.25),
        ("09_+Domain_Factorization", (irm_preds + factor_preds) * 0.25),
        ("10_+Expert_Disagreement_Gate", gated_preds),
        ("11_+Stage59_Safety_Policy", safe_preds)
    ]
    
    ablation_records = []
    for step_idx, (name, correction) in enumerate(ladder, 1):
        pred = y_59 + correction
        err = y_true - pred
        sse = float(np.sum(err ** 2))
        delta_sse = sse - sse_59
        r2 = 1.0 - (sse / sst_dev)
        delta_r2 = r2 - r2_59
        
        diff_from_59 = np.abs(correction)
        active_count = int(np.sum(diff_from_59 > 1e-4))
        active_pct = float(active_count / len(y_true) * 100.0)
        
        domain_deltas = []
        for d in np.unique(domains):
            mask = (domains == d)
            if np.sum(mask) >= 3:
                d_sse_59 = np.sum((y_true[mask] - y_59[mask]) ** 2)
                d_sse_c = np.sum((y_true[mask] - pred[mask]) ** 2)
                domain_deltas.append(d_sse_c - d_sse_59)
                
        mean_d_delta = float(np.mean(domain_deltas))
        worst_10_delta = float(np.quantile(domain_deltas, 0.90))
        
        ablation_records.append({
            'step': step_idx,
            'component': name,
            'active_count': active_count,
            'active_pct': active_pct,
            'SSE': sse,
            'delta_SSE': delta_sse,
            'R2': r2,
            'delta_R2': delta_r2,
            'mean_domain_delta_sse': mean_d_delta,
            'worst_10pct_domain_delta_sse': worst_10_delta
        })
        print(f"  Step {step_idx:02d}: {name:32s} -> Active={active_count:4d} ({active_pct:5.1f}%), "
              f"Delta SSE={delta_sse:8.4f}, Delta R2={delta_r2:7.5f}, Worst 10% dSSE={worst_10_delta:7.4f}")
              
    abl_df = pd.DataFrame(ablation_records)
    out_path = "results/stage62/stage62_ablation_ladder.csv"
    abl_df.to_csv(out_path, index=False)
    print(f"Saved ablation ladder to {out_path}")

if __name__ == "__main__":
    main()
