"""
Stage 74 - Script 20: Rigorous Statistical Validation Battery
Executes complete inferential testing battery on the official benchmark:
  1. 10,000 Mutation-level bootstrap resamples
  2. 10,000 Complex-cluster bootstrap resamples
  3. 10,000 Paired label-permutation tests
  4. 93-Complex non-parametric sign test (exact binomial)
  5. Wilcoxon signed-rank test across complex error pairs
Reports 95% Confidence Intervals for Delta SSE and Delta R^2, and exact p-values.
Outputs:
  results/stage74/STAGE74_BOOTSTRAP_RESULTS.csv
  results/stage74/stage74_statistical_tests.json
"""
import json
import os
import numpy as np
import pandas as pd
from scipy import stats

def main():
    print("=== Stage 74 - Step 20: Rigorous Statistical Validation Battery ===")
    os.makedirs("results/stage74", exist_ok=True)
    
    df_preds = pd.read_csv("results/stage74/STAGE74_PREDICTIONS.csv")
    y_true = df_preds['y_true'].values
    y_s66 = df_preds['y_stage66'].values
    y_s74 = df_preds['y_stage74'].values
    complexes = df_preds['complex_id'].values
    N = len(y_true)
    SST = 1444.0118
    
    e66_sq = (y_true - y_s66)**2
    e74_sq = (y_true - y_s74)**2
    delta_sq = e74_sq - e66_sq
    obs_dsse = float(np.sum(delta_sq))
    obs_dr2 = float(-obs_dsse / SST)
    
    rng = np.random.RandomState(42)
    B = 10000
    
    # 1. 10,000 Mutation-Level Bootstrap
    print("  Running 10,000 Mutation-Level Bootstrap Resamples...")
    boot_dsse_mut = np.zeros(B)
    for b in range(B):
        idx = rng.choice(N, size=N, replace=True)
        boot_dsse_mut[b] = np.sum(delta_sq[idx])
        
    ci_mut_dsse = [float(np.percentile(boot_dsse_mut, 2.5)), float(np.percentile(boot_dsse_mut, 97.5))]
    boot_dr2_mut = -boot_dsse_mut / SST
    ci_mut_dr2 = [float(np.percentile(boot_dr2_mut, 2.5)), float(np.percentile(boot_dr2_mut, 97.5))]
    p_val_mut_boot = float(np.mean(boot_dsse_mut >= 0))
    
    # 2. 10,000 Complex-Cluster Bootstrap
    print("  Running 10,000 Complex-Cluster Bootstrap Resamples...")
    unique_c = np.unique(complexes)
    n_c = len(unique_c)
    complex_to_indices = {c: np.where(complexes == c)[0] for c in unique_c}
    complex_delta_sum = {c: np.sum(delta_sq[complex_to_indices[c]]) for c in unique_c}
    c_deltas_array = np.array([complex_delta_sum[c] for c in unique_c])
    
    boot_dsse_clust = np.zeros(B)
    for b in range(B):
        sampled_c = rng.choice(n_c, size=n_c, replace=True)
        boot_dsse_clust[b] = np.sum(c_deltas_array[sampled_c])
        
    ci_clust_dsse = [float(np.percentile(boot_dsse_clust, 2.5)), float(np.percentile(boot_dsse_clust, 97.5))]
    boot_dr2_clust = -boot_dsse_clust / SST
    ci_clust_dr2 = [float(np.percentile(boot_dr2_clust, 2.5)), float(np.percentile(boot_dr2_clust, 97.5))]
    p_val_clust_boot = float(np.mean(boot_dsse_clust >= 0))
    
    # 3. 10,000 Paired Permutation Test
    print("  Running 10,000 Paired Permutations...")
    perm_dsse = np.zeros(B)
    for b in range(B):
        signs = rng.choice([-1.0, 1.0], size=N)
        perm_dsse[b] = np.sum(delta_sq * signs)
        
    p_val_perm = float(np.mean(perm_dsse <= obs_dsse))
    
    # 4. 93-Complex Sign Test
    c_s66_sse = np.array([np.sum(e66_sq[complex_to_indices[c]]) for c in unique_c])
    c_s74_sse = np.array([np.sum(e74_sq[complex_to_indices[c]]) for c in unique_c])
    c_diff = c_s74_sse - c_s66_sse
    
    wins = int(np.sum(c_diff < -1e-5))
    losses = int(np.sum(c_diff > 1e-5))
    ties = int(np.sum(np.abs(c_diff) <= 1e-5))
    n_non_ties = wins + losses
    
    if n_non_ties > 0:
        res_sign = stats.binomtest(wins, n_non_ties, p=0.5, alternative='greater')
        p_val_sign = float(res_sign.pvalue)
    else:
        p_val_sign = 1.0
        
    # 5. Wilcoxon Signed-Rank Test
    if n_non_ties > 0:
        res_wilcoxon = stats.wilcoxon(c_s74_sse, c_s66_sse, alternative='less')
        p_val_wilcoxon = float(res_wilcoxon.pvalue)
    else:
        p_val_wilcoxon = 1.0
        
    print("\n" + "="*70)
    print("STAGE 74 STATISTICAL INFERENCE SUMMARY")
    print("="*70)
    print(f"  Observed Delta SSE:           {obs_dsse:+9.4f}")
    print(f"  Observed Delta R²:            {obs_dr2:+9.6f}")
    print(f"  Mutation Bootstrap 95% CI:    [{ci_mut_dsse[0]:+.4f}, {ci_mut_dsse[1]:+.4f}] (p = {p_val_mut_boot:.6f})")
    print(f"  Mutation Delta R² 95% CI:     [{ci_mut_dr2[0]:+.6f}, {ci_mut_dr2[1]:+.6f}]")
    print(f"  Cluster Bootstrap 95% CI:     [{ci_clust_dsse[0]:+.4f}, {ci_clust_dsse[1]:+.4f}] (p = {p_val_clust_boot:.6f})")
    print(f"  Cluster Delta R² 95% CI:      [{ci_clust_dr2[0]:+.6f}, {ci_clust_dr2[1]:+.6f}]")
    print(f"  Paired Permutation p-value:   {p_val_perm:.6f}")
    print(f"  93-Complex Sign Test:         {wins} Wins / {losses} Losses / {ties} Ties (p = {p_val_sign:.6f})")
    print(f"  Wilcoxon Signed-Rank p-value: {p_val_wilcoxon:.6f}")
    print("="*70 + "\n")
    
    # Save STAGE74_BOOTSTRAP_RESULTS.csv (percentiles of bootstrap distributions)
    percentiles = [0.5, 1, 2.5, 5, 10, 25, 50, 75, 90, 95, 97.5, 99, 99.5]
    records = []
    for p in percentiles:
        records.append({
            "percentile": p,
            "mut_boot_dsse": float(np.percentile(boot_dsse_mut, p)),
            "mut_boot_dr2": float(np.percentile(boot_dr2_mut, p)),
            "clust_boot_dsse": float(np.percentile(boot_dsse_clust, p)),
            "clust_boot_dr2": float(np.percentile(boot_dr2_clust, p)),
            "perm_null_dsse": float(np.percentile(perm_dsse, p))
        })
    df_boot_out = pd.DataFrame(records)
    out_csv = "results/stage74/STAGE74_BOOTSTRAP_RESULTS.csv"
    df_boot_out.to_csv(out_csv, index=False)
    print(f"  Saved STAGE74_BOOTSTRAP_RESULTS.csv")
    
    test_metrics = {
        "observed_delta_sse": obs_dsse,
        "observed_delta_r2": obs_dr2,
        "mutation_bootstrap": {
            "ci_95_delta_sse": ci_mut_dsse,
            "ci_95_delta_r2": ci_mut_dr2,
            "p_value_one_sided": p_val_mut_boot
        },
        "cluster_bootstrap": {
            "ci_95_delta_sse": ci_clust_dsse,
            "ci_95_delta_r2": ci_clust_dr2,
            "p_value_one_sided": p_val_clust_boot
        },
        "paired_permutation": {
            "n_permutations": B,
            "p_value": p_val_perm
        },
        "sign_test": {
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "net_wins": wins - losses,
            "p_value": p_val_sign
        },
        "wilcoxon_test": {
            "p_value": p_val_wilcoxon
        },
        "statistically_superior": bool(obs_dsse < 0 and p_val_sign < 0.05 and ci_mut_dsse[1] < 0)
    }
    with open("results/stage74/stage74_statistical_tests.json", "w") as f:
        json.dump(test_metrics, f, indent=2)
    print(f"  Saved stage74_statistical_tests.json")

if __name__ == "__main__":
    main()
