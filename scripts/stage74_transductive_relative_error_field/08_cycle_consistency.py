"""
Stage 74 - Script 08: Pairwise Cycle Consistency Verification
Evaluates 3-cycle consistency across triplets (a, b, c) within each complex:
  Cycle violation: Delta_cycle = |r_hat_ab + r_hat_bc - r_hat_ac|
Calculates:
  - Mean cycle residual
  - 95th percentile cycle residual
  - Worst cycle residual
  - Complex-level cycle consistency score S_cycle = exp(-mean_cycle_err)
Outputs:
  results/stage74/STAGE74_CYCLE_CONSISTENCY.csv
  results/stage74/stage74_cycle_consistency_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd

def compute_cycle_consistency(df_pairs, pair_pred_col="predicted_pairwise_residual"):
    complexes = df_pairs['complex_id'].unique()
    complex_cycle_stats = []
    
    all_cycle_errors = []
    
    for c in complexes:
        c_pairs = df_pairs[df_pairs['complex_id'] == c]
        # Build lookup table of predicted differences
        pair_dict = {}
        for _, row in c_pairs.iterrows():
            i = int(row['idx_i'])
            j = int(row['idx_j'])
            val = float(row[pair_pred_col])
            pair_dict[(i, j)] = val
            pair_dict[(j, i)] = -val
            
        nodes = sorted(list(set([k[0] for k in pair_dict.keys()])))
        k = len(nodes)
        
        cycle_errs = []
        if k >= 3:
            for a_idx in range(k):
                a = nodes[a_idx]
                for b_idx in range(a_idx + 1, k):
                    b = nodes[b_idx]
                    if (a, b) not in pair_dict:
                        continue
                    r_ab = pair_dict[(a, b)]
                    for c_idx in range(b_idx + 1, k):
                        d = nodes[c_idx]
                        if (b, d) in pair_dict and (a, d) in pair_dict:
                            r_bd = pair_dict[(b, d)]
                            r_ad = pair_dict[(a, d)]
                            # Cycle: r_ab + r_bd - r_ad should be ~ 0
                            err = abs(r_ab + r_bd - r_ad)
                            cycle_errs.append(err)
                            all_cycle_errors.append(err)
                            
        if len(cycle_errs) > 0:
            mean_err = float(np.mean(cycle_errs))
            p95_err = float(np.percentile(cycle_errs, 95))
            worst_err = float(np.max(cycle_errs))
            n_cycles = len(cycle_errs)
        else:
            mean_err = 0.0
            p95_err = 0.0
            worst_err = 0.0
            n_cycles = 0
            
        consistency_score = float(np.exp(-mean_err))
        
        complex_cycle_stats.append({
            "complex_id": c,
            "n_nodes": k,
            "n_triplet_cycles": n_cycles,
            "mean_cycle_error": mean_err,
            "p95_cycle_error": p95_err,
            "worst_cycle_error": worst_err,
            "cycle_consistency_score": consistency_score
        })
        
    return pd.DataFrame(complex_cycle_stats), all_cycle_errors

def main():
    print("=== Stage 74 - Step 08: Pairwise Cycle Consistency Verification ===")
    os.makedirs("results/stage74", exist_ok=True)
    
    # 1. Benchmark Pairwise Predictions
    df_pairs_bench = pd.read_csv("results/stage74/STAGE74_PAIRWISE_PREDICTIONS.csv")
    df_cycle_bench, all_errs_bench = compute_cycle_consistency(df_pairs_bench, "predicted_pairwise_residual")
    
    # Save STAGE74_CYCLE_CONSISTENCY.csv
    out_csv = "results/stage74/STAGE74_CYCLE_CONSISTENCY.csv"
    df_cycle_bench.to_csv(out_csv, index=False)
    print(f"  Saved STAGE74_CYCLE_CONSISTENCY.csv ({len(df_cycle_bench)} complexes)")
    
    # 2. Global Cycle Metrics
    mean_cycle_err = float(np.mean(all_errs_bench)) if len(all_errs_bench) > 0 else 0.0
    p95_cycle_err = float(np.percentile(all_errs_bench, 95)) if len(all_errs_bench) > 0 else 0.0
    worst_cycle_err = float(np.max(all_errs_bench)) if len(all_errs_bench) > 0 else 0.0
    
    print("\n  Cycle Consistency Audit Summary (Benchmark):")
    print(f"    Total Evaluated 3-Cycles: {len(all_errs_bench)}")
    print(f"    Mean Cycle Error:         {mean_cycle_err:.4f}")
    print(f"    95th Percentile Error:    {p95_cycle_err:.4f}")
    print(f"    Worst Cycle Error:        {worst_cycle_err:.4f}")
    print(f"    Average Complex Score:    {df_cycle_bench['cycle_consistency_score'].mean():.4f}")
    
    metrics = {
        "n_evaluated_cycles": len(all_errs_bench),
        "mean_cycle_error": mean_cycle_err,
        "p95_cycle_error": p95_cycle_err,
        "worst_cycle_error": worst_cycle_err,
        "n_complexes_with_cycles": int((df_cycle_bench['n_triplet_cycles'] > 0).sum())
    }
    with open("results/stage74/stage74_cycle_consistency_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
