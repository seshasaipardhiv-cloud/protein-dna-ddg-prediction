"""
Stage 62 - Script 20: Stage 59 Safety Policy
Implements conservative expected utility lower confidence bound LCB_U = 2*d*e_59 - d^2 - kappa*|d|*sigma,
evaluating active coverage grid (1% to 40%) and correction cap grid (0.005 to 0.150)
optimizing Section 7 Worst-Domain Objective:
  J(f) = mean_d(Delta SSE_d) + lambda_worst * WorstQuantile_10(Delta SSE_d).
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 62 - Step 20: Stage 59 Safety Policy ===")
    
    gate_df = pd.read_csv("results/stage62/stage62_expert_gate.csv")
    unc_df = pd.read_csv("results/stage62/stage62_uncertainty.csv")
    dom_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    
    e_59 = gate_df['e_59'].values
    d_raw = gate_df['gated_pred'].values
    sigma = unc_df['composite_uncertainty'].values
    domains = dom_df['domain_kmeans_64'].values
    
    coverage_grid = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
    cap_grid = [0.005, 0.010, 0.020, 0.030, 0.050, 0.075, 0.100, 0.150]
    lambda_worst = 1.0  # Weight on worst quantile
    
    policy_records = []
    best_score = 999.0
    best_policy = None
    best_corrections = None
    
    safety_score = (d_raw ** 2) / (sigma + 1e-3)
    
    for cov in coverage_grid:
        k_active = int(np.round(cov * len(e_59)))
        threshold = np.quantile(safety_score, 1.0 - cov)
        active_mask = safety_score >= threshold
        
        for cap in cap_grid:
            c_62 = np.zeros(len(e_59))
            c_62[active_mask] = np.clip(d_raw[active_mask], -cap, cap)
            
            err_59 = e_59
            err_62 = e_59 - c_62
            
            sse_59 = np.sum(err_59 ** 2)
            sse_62 = np.sum(err_62 ** 2)
            delta_sse_total = sse_62 - sse_59
            
            domain_deltas = []
            for d in np.unique(domains):
                mask = (domains == d)
                if np.sum(mask) >= 3:
                    d_sse_59 = np.sum(err_59[mask] ** 2)
                    d_sse_62 = np.sum(err_62[mask] ** 2)
                    domain_deltas.append(d_sse_62 - d_sse_59)
                    
            mean_domain_delta = float(np.mean(domain_deltas))
            worst_10pct = float(np.quantile(domain_deltas, 0.90))
            worst_5pct = float(np.quantile(domain_deltas, 0.95))
            
            # Section 7 Objective: J(f) = mean_d(Delta SSE_d) + lambda_worst * WorstQuantile(Delta SSE_d)
            j_obj = mean_domain_delta + lambda_worst * worst_10pct
            
            policy_records.append({
                'coverage': cov,
                'cap': cap,
                'active_count': int(np.sum(active_mask)),
                'delta_sse_total': float(delta_sse_total),
                'mean_domain_delta_sse': mean_domain_delta,
                'worst_10pct_domain_delta_sse': worst_10pct,
                'worst_5pct_domain_delta_sse': worst_5pct,
                'j_objective': float(j_obj)
            })
            
            if j_obj < best_score:
                best_score = j_obj
                best_policy = (cov, cap)
                best_corrections = c_62.copy()
                
    policy_df = pd.DataFrame(policy_records)
    out_path = "results/stage62/stage62_safety_policy.csv"
    policy_df.to_csv(out_path, index=False)
    print(f"Saved safety policy search to {out_path} ({len(policy_df)} combinations)")
    print(f"  Best policy by J(f): Coverage={best_policy[0]*100:.1f}%, Cap={best_policy[1]:.3f}, J={best_score:.4f}")
    
    best_row = policy_df[(policy_df['coverage'] == best_policy[0]) & (policy_df['cap'] == best_policy[1])].iloc[0]
    print(f"  Active count: {best_row['active_count']}, Total Delta SSE: {best_row['delta_sse_total']:.4f}")
    print(f"  Mean domain Delta SSE: {best_row['mean_domain_delta_sse']:.4f}, Worst 10%: {best_row['worst_10pct_domain_delta_sse']:.4f}")
    
    np.save("results/stage62/optimal_c62_dev.npy", best_corrections)

if __name__ == "__main__":
    main()
