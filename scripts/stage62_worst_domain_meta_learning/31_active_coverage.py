"""
Stage 62 - Script 31: Active Coverage
Performs comprehensive analysis of active coverage levels (1%, 2%, 5%, 10%, 15%, 20%, 30%, 40%)
documenting trade-offs between total SSE improvement and worst-domain tail stability.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 62 - Step 31: Active Coverage Analysis ===")
    
    gate_df = pd.read_csv("results/stage62/stage62_expert_gate.csv")
    unc_df = pd.read_csv("results/stage62/stage62_uncertainty.csv")
    dom_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    
    e_59 = gate_df['e_59'].values
    d_raw = gate_df['gated_pred'].values
    sigma = unc_df['composite_uncertainty'].values
    domains = dom_df['domain_kmeans_64'].values
    
    coverage_grid = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
    cap = 0.150
    safety_score = (d_raw ** 2) / (sigma + 1e-3)
    
    records = []
    for cov in coverage_grid:
        k_active = int(np.round(cov * len(e_59)))
        threshold = np.quantile(safety_score, 1.0 - cov)
        active_mask = safety_score >= threshold
        
        c = np.zeros(len(e_59))
        c[active_mask] = np.clip(d_raw[active_mask], -cap, cap)
        
        delta_sse_total = float(np.sum((e_59 - c) ** 2) - np.sum(e_59 ** 2))
        
        domain_deltas = []
        for d in np.unique(domains):
            mask = (domains == d)
            if np.sum(mask) >= 3:
                d_sse_59 = np.sum(e_59[mask] ** 2)
                d_sse_c = np.sum((e_59[mask] - c[mask]) ** 2)
                domain_deltas.append(d_sse_c - d_sse_59)
                
        mean_d = float(np.mean(domain_deltas))
        worst_10 = float(np.quantile(domain_deltas, 0.90))
        worst_max = float(np.max(domain_deltas))
        
        is_selected = (cov == 0.10)
        
        records.append({
            'coverage_target_pct': cov * 100.0,
            'active_mutations': int(np.sum(active_mask)),
            'actual_coverage_pct': float(np.sum(active_mask) / len(e_59) * 100.0),
            'correction_cap': cap,
            'mean_abs_correction': float(np.mean(np.abs(c[active_mask]))),
            'max_abs_correction': float(np.max(np.abs(c))),
            'delta_sse_total': delta_sse_total,
            'mean_domain_delta_sse': mean_d,
            'worst_10pct_domain_delta_sse': worst_10,
            'worst_domain_delta_sse': worst_max,
            'status': 'SELECTED_CHAMPION' if is_selected else 'TESTED'
        })
        print(f"  Coverage {cov*100:4.1f}%: Active={int(np.sum(active_mask)):4d}, Total Delta SSE={delta_sse_total:8.4f}, "
              f"Mean dSSE={mean_d:7.4f}, Worst 10% dSSE={worst_10:7.4f} -> {'SELECTED' if is_selected else 'TESTED'}")
              
    out_df = pd.DataFrame(records)
    out_path = "results/stage62/stage62_active_coverage.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved active coverage grid to {out_path}")

if __name__ == "__main__":
    main()
