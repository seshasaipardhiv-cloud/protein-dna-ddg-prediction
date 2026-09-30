"""
Stage 71 - Script 18: Statistical Significance & Bootstrap Validation
Conducts rigorous statistical tests comparing Stage 71 vs Stage 66:
  1. Mutation-Level Paired Bootstrap (10,000 resamples)
  2. Complex-Cluster Block Bootstrap (10,000 resamples)
  3. Paired Permutation Test (10,000 permutations)
  4. Sign Test & Wilcoxon Signed-Rank Test across 93 complexes
Outputs:
  results/stage71/STAGE71_BOOTSTRAP_RESULTS.csv
  results/stage71/stage71_statistical_validation.json
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

def main():
    print("=== Stage 71 - Step 18: Statistical Significance & Bootstrap Validation ===")
    os.makedirs("results/stage71", exist_ok=True)
    
    df_pred = pd.read_csv("results/stage71/STAGE71_PREDICTIONS.csv")
    y_true = df_pred['y_true'].values
    y_s66 = df_pred['y_stage66'].values
    y_s71 = df_pred['y_stage71'].values
    complex_ids = df_pred['complex_id'].values
    unique_complexes = np.unique(complex_ids)
    
    N = len(y_true)
    SST = 1444.0118
    n_boot = 10000
    rng = np.random.RandomState(42)
    
    # 1. Mutation-Level Paired Bootstrap
    print(f"  Running Mutation-Level Bootstrap ({n_boot:,} iterations)...")
    boot_d_sse_mut = np.zeros(n_boot)
    boot_d_r2_mut = np.zeros(n_boot)
    
    for b in range(n_boot):
        idx = rng.randint(0, N, size=N)
        sse_66_b = np.sum((y_true[idx] - y_s66[idx])**2)
        sse_71_b = np.sum((y_true[idx] - y_s71[idx])**2)
        d_sse = sse_71_b - sse_66_b
        boot_d_sse_mut[b] = d_sse
        boot_d_r2_mut[b] = - (d_sse / SST)
        
    ci_d_sse_mut = [float(np.percentile(boot_d_sse_mut, 2.5)), float(np.percentile(boot_d_sse_mut, 97.5))]
    ci_d_r2_mut = [float(np.percentile(boot_d_r2_mut, 2.5)), float(np.percentile(boot_d_r2_mut, 97.5))]
    p_val_mut = float(np.mean(boot_d_sse_mut >= 0))
    
    # 2. Complex-Cluster Block Bootstrap
    print(f"  Running Complex-Cluster Bootstrap ({n_boot:,} iterations)...")
    boot_d_sse_cluster = np.zeros(n_boot)
    boot_d_r2_cluster = np.zeros(n_boot)
    n_comps = len(unique_complexes)
    
    # Pre-aggregate per-complex errors
    comp_diffs = []
    comp_sse_66 = []
    comp_sse_71 = []
    for c in unique_complexes:
        c_idx = np.where(complex_ids == c)[0]
        s66_c = np.sum((y_true[c_idx] - y_s66[c_idx])**2)
        s71_c = np.sum((y_true[c_idx] - y_s71[c_idx])**2)
        comp_sse_66.append(s66_c)
        comp_sse_71.append(s71_c)
        comp_diffs.append(s71_c - s66_c)
    comp_diffs = np.array(comp_diffs)
    comp_sse_66 = np.array(comp_sse_66)
    comp_sse_71 = np.array(comp_sse_71)
    
    for b in range(n_boot):
        c_boot = rng.randint(0, n_comps, size=n_comps)
        d_sse = np.sum(comp_diffs[c_boot])
        boot_d_sse_cluster[b] = d_sse
        boot_d_r2_cluster[b] = - (d_sse / SST)
        
    ci_d_sse_cluster = [float(np.percentile(boot_d_sse_cluster, 2.5)), float(np.percentile(boot_d_sse_cluster, 97.5))]
    ci_d_r2_cluster = [float(np.percentile(boot_d_r2_cluster, 2.5)), float(np.percentile(boot_d_r2_cluster, 97.5))]
    p_val_cluster = float(np.mean(boot_d_sse_cluster >= 0))
    
    # 3. Paired Permutation Test
    print(f"  Running Paired Permutation Test ({n_boot:,} permutations)...")
    sq_err_66 = (y_true - y_s66)**2
    sq_err_71 = (y_true - y_s71)**2
    true_diff = np.sum(sq_err_71 - sq_err_66)
    
    diff_arr = sq_err_71 - sq_err_66
    perm_diffs = np.zeros(n_boot)
    for b in range(n_boot):
        flips = rng.choice([-1, 1], size=N)
        perm_diffs[b] = np.sum(diff_arr * flips)
    p_val_perm = float(np.mean(np.abs(perm_diffs) >= np.abs(true_diff)))
    
    # 4. Complex-Level Wilcoxon Signed-Rank Test & Sign Test
    w_stat, p_val_wilcoxon = wilcoxon(comp_sse_71, comp_sse_66, alternative='two-sided')
    n_wins = int(np.sum(comp_diffs < 0))
    n_losses = int(np.sum(comp_diffs > 0))
    
    print("\n  === Statistical Validation Summary ===")
    print(f"    Observed Delta SSE:           {true_diff:+9.4f}")
    print(f"    Observed Delta R^2:           {-true_diff / SST:+.6f}")
    print(f"    Mutation 95% CI (Delta SSE):  [{ci_d_sse_mut[0]:+.2f}, {ci_d_sse_mut[1]:+.2f}]")
    print(f"    Mutation 95% CI (Delta R^2):  [{ci_d_r2_mut[0]:+.6f}, {ci_d_r2_mut[1]:+.6f}] (p = {p_val_mut:.4f})")
    print(f"    Cluster 95% CI (Delta SSE):   [{ci_d_sse_cluster[0]:+.2f}, {ci_d_sse_cluster[1]:+.2f}]")
    print(f"    Cluster 95% CI (Delta R^2):   [{ci_d_r2_cluster[0]:+.6f}, {ci_d_r2_cluster[1]:+.6f}] (p = {p_val_cluster:.4f})")
    print(f"    Permutation Test p-value:     {p_val_perm:.4f}")
    print(f"    Wilcoxon Signed-Rank p-value: {float(p_val_wilcoxon):.4f}")
    print(f"    Complex Win / Loss Ratio:     {n_wins} Wins / {n_losses} Losses")
    
    # Save Bootstrap CSV
    df_boot = pd.DataFrame({
        "test_name": [
            "Mutation_Paired_Bootstrap",
            "Complex_Cluster_Bootstrap",
            "Paired_Permutation_Test",
            "Complex_Wilcoxon_Test"
        ],
        "delta_sse_observed": [true_diff, true_diff, true_diff, true_diff],
        "ci_lower_delta_sse": [ci_d_sse_mut[0], ci_d_sse_cluster[0], np.nan, np.nan],
        "ci_upper_delta_sse": [ci_d_sse_mut[1], ci_d_sse_cluster[1], np.nan, np.nan],
        "ci_lower_delta_r2": [ci_d_r2_mut[0], ci_d_r2_cluster[0], np.nan, np.nan],
        "ci_upper_delta_r2": [ci_d_r2_mut[1], ci_d_r2_cluster[1], np.nan, np.nan],
        "p_value": [p_val_mut, p_val_cluster, p_val_perm, float(p_val_wilcoxon)]
    })
    boot_file = "results/stage71/STAGE71_BOOTSTRAP_RESULTS.csv"
    df_boot.to_csv(boot_file, index=False)
    print(f"  Saved bootstrap results: {boot_file}")
    
    val_json = {
        "observed_delta_sse": true_diff,
        "observed_delta_r2": -true_diff / SST,
        "mutation_bootstrap": {
            "ci_95_delta_sse": ci_d_sse_mut,
            "ci_95_delta_r2": ci_d_r2_mut,
            "p_value": p_val_mut
        },
        "complex_cluster_bootstrap": {
            "ci_95_delta_sse": ci_d_sse_cluster,
            "ci_95_delta_r2": ci_d_r2_cluster,
            "p_value": p_val_cluster
        },
        "permutation_test": {
            "p_value": p_val_perm
        },
        "complex_level_sign_test": {
            "n_complexes": n_comps,
            "wins": n_wins,
            "losses": n_losses,
            "wilcoxon_p_value": float(p_val_wilcoxon)
        }
    }
    with open("results/stage71/stage71_statistical_validation.json", "w") as f:
        json.dump(val_json, f, indent=2)

if __name__ == "__main__":
    main()
