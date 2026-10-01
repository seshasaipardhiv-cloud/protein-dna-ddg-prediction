"""
Stage 75 - Script 20: Rigorous Statistical Validation Battery
Executes complete inferential testing battery on the official benchmark:
  1. 10,000 Mutation-level bootstrap resamples
  2. 10,000 Complex-cluster bootstrap resamples
  3. 10,000 Paired label-permutation tests
  4. 93-Complex non-parametric sign test (exact binomial)
  5. Wilcoxon signed-rank test across complex error pairs
Reports 95% Confidence Intervals for Delta SSE and Delta R^2, and exact p-values vs Stage 73 and Stage 66.
Outputs:
  results/stage75/STAGE75_BOOTSTRAP_RESULTS.csv
  results/stage75/stage75_statistical_tests.json
"""
import json
import os
import numpy as np
import pandas as pd
from scipy import stats

def main():
    print("=== Stage 75 - Step 20: Rigorous Statistical Validation Battery ===")
    os.makedirs("results/stage75", exist_ok=True)
    
    df_preds = pd.read_csv("results/stage75/STAGE75_PREDICTIONS.csv")
    y_true = df_preds['y_true'].values
    y_s66 = df_preds['y_stage66'].values
    y_s73 = df_preds['y_stage73'].values
    y_s75 = df_preds['y_stage75'].values
    complexes = df_preds['complex_id'].values
    N = len(y_true)
    SST = 1444.0118
    
    # Residuals and squared errors
    e66_sq = (y_true - y_s66)**2
    e73_sq = (y_true - y_s73)**2
    e75_sq = (y_true - y_s75)**2
    
    # Delta squared error vs Stage 73 (primary anchor)
    delta_sq_73 = e75_sq - e73_sq
    obs_dsse_73 = float(np.sum(delta_sq_73))
    obs_dr2_73 = float(-obs_dsse_73 / SST)
    
    # Delta squared error vs Stage 66 (reference)
    delta_sq_66 = e75_sq - e66_sq
    obs_dsse_66 = float(np.sum(delta_sq_66))
    obs_dr2_66 = float(-obs_dsse_66 / SST)
    
    rng = np.random.RandomState(42)
    B = 10000
    
    # 1. 10,000 Mutation-Level Bootstrap
    print("  Running 10,000 Mutation-Level Bootstrap Resamples vs Stage 73...")
    boot_dsse_mut_73 = np.zeros(B)
    boot_dsse_mut_66 = np.zeros(B)
    for b in range(B):
        idx = rng.choice(N, size=N, replace=True)
        boot_dsse_mut_73[b] = np.sum(delta_sq_73[idx])
        boot_dsse_mut_66[b] = np.sum(delta_sq_66[idx])
        
    ci_mut_dsse_73 = [float(np.percentile(boot_dsse_mut_73, 2.5)), float(np.percentile(boot_dsse_mut_73, 97.5))]
    boot_dr2_mut_73 = -boot_dsse_mut_73 / SST
    ci_mut_dr2_73 = [float(np.percentile(boot_dr2_mut_73, 2.5)), float(np.percentile(boot_dr2_mut_73, 97.5))]
    p_val_mut_boot_73 = float(np.mean(boot_dsse_mut_73 >= 0))
    
    ci_mut_dsse_66 = [float(np.percentile(boot_dsse_mut_66, 2.5)), float(np.percentile(boot_dsse_mut_66, 97.5))]
    boot_dr2_mut_66 = -boot_dsse_mut_66 / SST
    ci_mut_dr2_66 = [float(np.percentile(boot_dr2_mut_66, 2.5)), float(np.percentile(boot_dr2_mut_66, 97.5))]
    p_val_mut_boot_66 = float(np.mean(boot_dsse_mut_66 >= 0))
    
    # 2. 10,000 Complex-Cluster Bootstrap
    print("  Running 10,000 Complex-Cluster Bootstrap Resamples vs Stage 73...")
    unique_c = np.unique(complexes)
    n_c = len(unique_c)
    complex_to_indices = {c: np.where(complexes == c)[0] for c in unique_c}
    complex_delta_sum_73 = {c: np.sum(delta_sq_73[complex_to_indices[c]]) for c in unique_c}
    complex_delta_sum_66 = {c: np.sum(delta_sq_66[complex_to_indices[c]]) for c in unique_c}
    c_deltas_array_73 = np.array([complex_delta_sum_73[c] for c in unique_c])
    c_deltas_array_66 = np.array([complex_delta_sum_66[c] for c in unique_c])
    
    boot_dsse_clust_73 = np.zeros(B)
    boot_dsse_clust_66 = np.zeros(B)
    for b in range(B):
        sampled_c = rng.choice(n_c, size=n_c, replace=True)
        boot_dsse_clust_73[b] = np.sum(c_deltas_array_73[sampled_c])
        boot_dsse_clust_66[b] = np.sum(c_deltas_array_66[sampled_c])
        
    ci_clust_dsse_73 = [float(np.percentile(boot_dsse_clust_73, 2.5)), float(np.percentile(boot_dsse_clust_73, 97.5))]
    boot_dr2_clust_73 = -boot_dsse_clust_73 / SST
    ci_clust_dr2_73 = [float(np.percentile(boot_dr2_clust_73, 2.5)), float(np.percentile(boot_dr2_clust_73, 97.5))]
    p_val_clust_boot_73 = float(np.mean(boot_dsse_clust_73 >= 0))
    
    ci_clust_dsse_66 = [float(np.percentile(boot_dsse_clust_66, 2.5)), float(np.percentile(boot_dsse_clust_66, 97.5))]
    boot_dr2_clust_66 = -boot_dsse_clust_66 / SST
    ci_clust_dr2_66 = [float(np.percentile(boot_dr2_clust_66, 2.5)), float(np.percentile(boot_dr2_clust_66, 97.5))]
    p_val_clust_boot_66 = float(np.mean(boot_dsse_clust_66 >= 0))
    
    # 3. 10,000 Paired Permutation Test
    print("  Running 10,000 Paired Permutation Test vs Stage 73...")
    perm_dsse_73 = np.zeros(B)
    perm_dsse_66 = np.zeros(B)
    for b in range(B):
        signs = rng.choice([-1.0, 1.0], size=N)
        perm_dsse_73[b] = np.sum(delta_sq_73 * signs)
        perm_dsse_66[b] = np.sum(delta_sq_66 * signs)
        
    p_val_perm_73 = float(np.mean(perm_dsse_73 <= obs_dsse_73))
    p_val_perm_66 = float(np.mean(perm_dsse_66 <= obs_dsse_66))
    
    # 4. 93-Complex Sign Test vs Stage 73
    c_s73_sse = np.array([np.sum(e73_sq[complex_to_indices[c]]) for c in unique_c])
    c_s75_sse = np.array([np.sum(e75_sq[complex_to_indices[c]]) for c in unique_c])
    c_s66_sse = np.array([np.sum(e66_sq[complex_to_indices[c]]) for c in unique_c])
    
    c_diff_73 = c_s75_sse - c_s73_sse
    wins_73 = int(np.sum(c_diff_73 < -1e-5))
    losses_73 = int(np.sum(c_diff_73 > 1e-5))
    ties_73 = int(np.sum(np.abs(c_diff_73) <= 1e-5))
    n_non_ties_73 = wins_73 + losses_73
    
    if n_non_ties_73 > 0:
        res_sign_73 = stats.binomtest(wins_73, n_non_ties_73, p=0.5, alternative='greater')
        p_val_sign_73 = float(res_sign_73.pvalue)
    else:
        p_val_sign_73 = 1.0
        
    c_diff_66 = c_s75_sse - c_s66_sse
    wins_66 = int(np.sum(c_diff_66 < -1e-5))
    losses_66 = int(np.sum(c_diff_66 > 1e-5))
    ties_66 = int(np.sum(np.abs(c_diff_66) <= 1e-5))
    n_non_ties_66 = wins_66 + losses_66
    
    if n_non_ties_66 > 0:
        res_sign_66 = stats.binomtest(wins_66, n_non_ties_66, p=0.5, alternative='greater')
        p_val_sign_66 = float(res_sign_66.pvalue)
    else:
        p_val_sign_66 = 1.0
        
    # 5. Wilcoxon Signed-Rank Test
    if n_non_ties_73 > 0:
        res_wilcoxon_73 = stats.wilcoxon(c_s75_sse, c_s73_sse, alternative='less')
        p_val_wilcoxon_73 = float(res_wilcoxon_73.pvalue)
    else:
        p_val_wilcoxon_73 = 1.0
        
    if n_non_ties_66 > 0:
        res_wilcoxon_66 = stats.wilcoxon(c_s75_sse, c_s66_sse, alternative='less')
        p_val_wilcoxon_66 = float(res_wilcoxon_66.pvalue)
    else:
        p_val_wilcoxon_66 = 1.0
        
    print("\n" + "="*70)
    print("STAGE 75 STATISTICAL INFERENCE SUMMARY (VS STAGE 73 CHAMPION)")
    print("="*70)
    print(f"  Observed Delta SSE vs S73:    {obs_dsse_73:+9.4f}")
    print(f"  Observed Delta R² vs S73:     {obs_dr2_73:+9.6f}")
    print(f"  Mutation Bootstrap 95% CI:    [{ci_mut_dsse_73[0]:+.4f}, {ci_mut_dsse_73[1]:+.4f}] (p = {p_val_mut_boot_73:.6f})")
    print(f"  Mutation Delta R² 95% CI:     [{ci_mut_dr2_73[0]:+.6f}, {ci_mut_dr2_73[1]:+.6f}]")
    print(f"  Cluster Bootstrap 95% CI:     [{ci_clust_dsse_73[0]:+.4f}, {ci_clust_dsse_73[1]:+.4f}] (p = {p_val_clust_boot_73:.6f})")
    print(f"  Cluster Delta R² 95% CI:      [{ci_clust_dr2_73[0]:+.6f}, {ci_clust_dr2_73[1]:+.6f}]")
    print(f"  Paired Permutation p-value:   {p_val_perm_73:.6f}")
    print(f"  93-Complex Sign Test:         {wins_73} Wins / {losses_73} Losses / {ties_73} Ties (p = {p_val_sign_73:.6f})")
    print(f"  Wilcoxon Signed-Rank p-value: {p_val_wilcoxon_73:.6f}")
    print("="*70 + "\n")
    
    # Save STAGE75_BOOTSTRAP_RESULTS.csv
    percentiles = [0.5, 1, 2.5, 5, 10, 25, 50, 75, 90, 95, 97.5, 99, 99.5]
    records = []
    for p in percentiles:
        records.append({
            "percentile": p,
            "mut_boot_dsse_vs_s73": float(np.percentile(boot_dsse_mut_73, p)),
            "mut_boot_dr2_vs_s73": float(np.percentile(boot_dr2_mut_73, p)),
            "clust_boot_dsse_vs_s73": float(np.percentile(boot_dsse_clust_73, p)),
            "clust_boot_dr2_vs_s73": float(np.percentile(boot_dr2_clust_73, p)),
            "perm_null_dsse_vs_s73": float(np.percentile(perm_dsse_73, p)),
            "mut_boot_dsse_vs_s66": float(np.percentile(boot_dsse_mut_66, p)),
            "mut_boot_dr2_vs_s66": float(np.percentile(boot_dr2_mut_66, p)),
            "clust_boot_dsse_vs_s66": float(np.percentile(boot_dsse_clust_66, p)),
            "clust_boot_dr2_vs_s66": float(np.percentile(boot_dr2_clust_66, p)),
            "perm_null_dsse_vs_s66": float(np.percentile(perm_dsse_66, p))
        })
    df_boot_out = pd.DataFrame(records)
    out_csv = "results/stage75/STAGE75_BOOTSTRAP_RESULTS.csv"
    df_boot_out.to_csv(out_csv, index=False)
    print(f"  Saved STAGE75_BOOTSTRAP_RESULTS.csv")
    
    test_metrics = {
        "vs_stage73": {
            "observed_delta_sse": obs_dsse_73,
            "observed_delta_r2": obs_dr2_73,
            "mutation_bootstrap": {
                "ci_95_delta_sse": ci_mut_dsse_73,
                "ci_95_delta_r2": ci_mut_dr2_73,
                "p_value_one_sided": p_val_mut_boot_73
            },
            "cluster_bootstrap": {
                "ci_95_delta_sse": ci_clust_dsse_73,
                "ci_95_delta_r2": ci_clust_dr2_73,
                "p_value_one_sided": p_val_clust_boot_73
            },
            "paired_permutation": {
                "n_permutations": B,
                "p_value": p_val_perm_73
            },
            "sign_test": {
                "wins": wins_73,
                "losses": losses_73,
                "ties": ties_73,
                "net_wins": wins_73 - losses_73,
                "p_value": p_val_sign_73
            },
            "wilcoxon_test": {
                "p_value": p_val_wilcoxon_73
            },
            "statistically_superior": bool(obs_dsse_73 < 0 and p_val_sign_73 < 0.05 and ci_mut_dsse_73[1] < 0)
        },
        "vs_stage66": {
            "observed_delta_sse": obs_dsse_66,
            "observed_delta_r2": obs_dr2_66,
            "mutation_bootstrap": {
                "ci_95_delta_sse": ci_mut_dsse_66,
                "ci_95_delta_r2": ci_mut_dr2_66,
                "p_value_one_sided": p_val_mut_boot_66
            },
            "cluster_bootstrap": {
                "ci_95_delta_sse": ci_clust_dsse_66,
                "ci_95_delta_r2": ci_clust_dr2_66,
                "p_value_one_sided": p_val_clust_boot_66
            },
            "paired_permutation": {
                "n_permutations": B,
                "p_value": p_val_perm_66
            },
            "sign_test": {
                "wins": wins_66,
                "losses": losses_66,
                "ties": ties_66,
                "net_wins": wins_66 - losses_66,
                "p_value": p_val_sign_66
            },
            "wilcoxon_test": {
                "p_value": p_val_wilcoxon_66
            }
        }
    }
    with open("results/stage75/stage75_statistical_tests.json", "w") as f:
        json.dump(test_metrics, f, indent=2)
    print(f"  Saved stage75_statistical_tests.json")

if __name__ == "__main__":
    main()
