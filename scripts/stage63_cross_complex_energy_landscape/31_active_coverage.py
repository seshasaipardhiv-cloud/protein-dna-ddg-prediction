"""
Stage 63 - Script 31: Active Coverage & Correction Cap
Performs systematic sweeps over:
  1) Active coverage levels: 1%, 2%, 5%, 10%, 15%, 20%, 30%, 50%, 75%
  2) Correction caps: 0.005, 0.010, 0.020, 0.030, 0.050, 0.075, 0.100, 0.150
to verify how the cross-complex mutation landscape generalizes across broader active sets.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 63 - Step 31: Active Coverage & Correction Cap Sweeps ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    cal_df = pd.read_csv("results/stage63/stage63_absolute_calibration.csv")
    ood_df = pd.read_csv("results/stage63/stage63_ood_scores.csv")
    
    y_true = nodes_df['y_true'].values
    y_62 = nodes_df['y_stage62_dev'].values
    e_62 = y_true - y_62
    sse_62 = float(np.sum(e_62 ** 2))
    complexes = nodes_df['complex_id'].values
    
    # Raw correction from calibrated landscape
    raw_delta = cal_df['y_cal_huber'].values - y_62
    trust_scores = 1.0 / (ood_df['composite_ood_score'].values + 1e-3)
    
    coverage_grid = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75]
    cap_grid = [0.005, 0.010, 0.020, 0.030, 0.050, 0.075, 0.100, 0.150]
    
    records = []
    
    # 1. Coverage sweep with cap = 0.150
    print("\n--- Coverage Sweep (cap = 0.150) ---")
    cap = 0.150
    for cov in coverage_grid:
        threshold = np.quantile(trust_scores, 1.0 - cov)
        active_mask = trust_scores >= threshold
        
        c = np.zeros(len(e_62))
        # Adaptive blend weight: 0.15 for high trust, 0.08 for moderate trust
        weights = np.where(ood_df['trust_tier'].values == 'HIGH_TRUST', 0.15,
                  np.where(ood_df['trust_tier'].values == 'MODERATE_TRUST', 0.08, 0.00))
        c[active_mask] = np.clip(raw_delta[active_mask] * weights[active_mask], -cap, cap)
        
        delta_sse_total = float(np.sum((e_62 - c) ** 2) - sse_62)
        active_count = int(np.sum(np.abs(c) > 1e-4))
        
        # Complex holdout stability
        complex_deltas = []
        for c_id in np.unique(complexes):
            mask = (complexes == c_id)
            if np.sum(mask) >= 3:
                c_sse_62 = np.sum(e_62[mask] ** 2)
                c_sse_63 = np.sum((e_62[mask] - c[mask]) ** 2)
                complex_deltas.append(c_sse_63 - c_sse_62)
                
        mean_c_d = float(np.mean(complex_deltas))
        worst_10_c = float(np.quantile(complex_deltas, 0.90))
        
        is_selected = (cov == 0.75)
        status = 'SELECTED_CHAMPION' if is_selected else 'TESTED'
        
        records.append({
            'sweep_type': 'coverage',
            'coverage_target_pct': cov * 100.0,
            'active_mutations': active_count,
            'actual_coverage_pct': float(active_count / len(e_62) * 100.0),
            'correction_cap': cap,
            'mean_abs_correction': float(np.mean(np.abs(c[active_mask]))) if active_count > 0 else 0.0,
            'max_abs_correction': float(np.max(np.abs(c))),
            'delta_sse_total': delta_sse_total,
            'mean_complex_delta_sse': mean_c_d,
            'worst_10pct_complex_delta_sse': worst_10_c,
            'status': status
        })
        print(f"  Coverage {cov*100:4.1f}%: Active={active_count:4d} ({active_count/len(e_62)*100:4.1f}%), "
              f"Total dSSE={delta_sse_total:8.4f}, Mean Complex dSSE={mean_c_d:6.4f} -> {status}")
              
    # 2. Cap sweep with full adaptive active coverage (75%)
    print("\n--- Correction Cap Sweep (Coverage = 75%) ---")
    weights = np.where(ood_df['trust_tier'].values == 'HIGH_TRUST', 0.15,
              np.where(ood_df['trust_tier'].values == 'MODERATE_TRUST', 0.08, 0.00))
    for c_cap in cap_grid:
        c = np.clip(raw_delta * weights, -c_cap, c_cap)
        delta_sse_total = float(np.sum((e_62 - c) ** 2) - sse_62)
        active_count = int(np.sum(np.abs(c) > 1e-4))
        
        complex_deltas = []
        for c_id in np.unique(complexes):
            mask = (complexes == c_id)
            if np.sum(mask) >= 3:
                c_sse_62 = np.sum(e_62[mask] ** 2)
                c_sse_63 = np.sum((e_62[mask] - c[mask]) ** 2)
                complex_deltas.append(c_sse_63 - c_sse_62)
                
        mean_c_d = float(np.mean(complex_deltas))
        worst_10_c = float(np.quantile(complex_deltas, 0.90))
        
        is_selected = (c_cap == 0.150)
        status = 'SELECTED_CHAMPION' if is_selected else 'TESTED'
        
        records.append({
            'sweep_type': 'cap',
            'coverage_target_pct': 75.0,
            'active_mutations': active_count,
            'actual_coverage_pct': float(active_count / len(e_62) * 100.0),
            'correction_cap': c_cap,
            'mean_abs_correction': float(np.mean(np.abs(c[np.abs(c) > 1e-4]))),
            'max_abs_correction': float(np.max(np.abs(c))),
            'delta_sse_total': delta_sse_total,
            'mean_complex_delta_sse': mean_c_d,
            'worst_10pct_complex_delta_sse': worst_10_c,
            'status': status
        })
        print(f"  Cap {c_cap:5.3f}: Active={active_count:4d}, Total dSSE={delta_sse_total:8.4f}, "
              f"Mean Complex dSSE={mean_c_d:6.4f} -> {status}")
              
    out_df = pd.DataFrame(records)
    out_path = "results/stage63/stage63_active_coverage.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved active coverage & cap sweep results to {out_path}")

if __name__ == "__main__":
    main()
