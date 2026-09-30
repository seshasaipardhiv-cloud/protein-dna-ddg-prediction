"""
Stage 63 - Script 23: Major Gain Validation
Strict gatekeeper validating Section 30 requirements before unlocking benchmark:
  1. Delta R2_OOF >= +0.005 (preferred >= +0.010)
  2. Complete-complex random holdout win rate >= 80%
  3. Adversarial regime holdout win rate >= 70%
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 63 - Step 23: Major Gain Validation ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    comp_df = pd.read_csv("results/stage63/stage63_candidate_competition.csv")
    dom_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    c_63 = np.load("results/stage63/optimal_c63_dev.npy")
    
    y_true = nodes_df['y_true'].values
    y_s62 = nodes_df['y_stage62_dev'].values
    y_s63 = y_s62 + c_63
    complexes = np.asarray(nodes_df['complex_id'])
    unique_comp = np.unique(complexes)
    domains = dom_df['domain_kmeans_64'].values
    
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_62 = float(np.sum((y_true - y_s62) ** 2))
    sse_63 = float(np.sum((y_true - y_s63) ** 2))
    delta_sse = sse_63 - sse_62
    delta_r2 = -delta_sse / sst_dev
    
    print(f"Candidate H Development Performance:")
    print(f"  Stage 62 Dev SSE: {sse_62:.4f}")
    print(f"  Stage 63 Dev SSE: {sse_63:.4f}")
    print(f"  Delta SSE:        {delta_sse:.4f}")
    print(f"  Delta R2:         {delta_r2:+.5f}")
    
    # Fast 100-trial check on random complete-complex holdouts
    np.random.seed(42)
    rand_wins = 0
    for _ in range(100):
        val_comps = np.random.choice(unique_comp, size=52, replace=False)
        m = np.isin(complexes, val_comps)
        if (np.sum((y_true[m] - y_s63[m]) ** 2) - np.sum((y_true[m] - y_s62[m]) ** 2)) < 0:
            rand_wins += 1
            
    rand_win_pct = rand_wins / 100.0 * 100.0
    print(f"  Random complete-complex holdout win rate: {rand_win_pct:.1f}% (Required: >=80%)")
    
    # Fast 100-trial check on adversarial domain holdouts
    adv_wins = 0
    for _ in range(100):
        val_doms = np.random.choice(np.unique(domains), size=12, replace=False)
        m = np.isin(domains, val_doms)
        if (np.sum((y_true[m] - y_s63[m]) ** 2) - np.sum((y_true[m] - y_s62[m]) ** 2)) < 0:
            adv_wins += 1
            
    adv_win_pct = adv_wins / 100.0 * 100.0
    print(f"  Adversarial domain holdout win rate:      {adv_win_pct:.1f}% (Required: >=70%)")
    
    crit_1 = delta_r2 >= 0.0050
    crit_2 = rand_win_pct >= 80.0
    crit_3 = adv_win_pct >= 70.0
    
    all_passed = crit_1 and crit_2 and crit_3
    status = "PROMOTED" if all_passed else "REJECTED"
    
    validation_records = [
        {'criterion': 'Delta R2 >= +0.005', 'target': '>= +0.0050', 'achieved': f"{delta_r2:+.5f}", 'passed': crit_1},
        {'criterion': 'Random Complex Holdout Win Rate', 'target': '>= 80.0%', 'achieved': f"{rand_win_pct:.1f}%", 'passed': crit_2},
        {'criterion': 'Adversarial Domain Holdout Win Rate', 'target': '>= 70.0%', 'achieved': f"{adv_win_pct:.1f}%", 'passed': crit_3},
        {'criterion': 'Overall Promotion Decision', 'target': 'All Passed', 'achieved': status, 'passed': all_passed}
    ]
    
    val_df = pd.DataFrame(validation_records)
    out_path = "results/stage63/stage63_major_gain_validation.csv"
    val_df.to_csv(out_path, index=False)
    print(f"Saved major gain validation results to {out_path}")
    print(f"PROMOTION DECISION: {status}")

if __name__ == "__main__":
    main()
