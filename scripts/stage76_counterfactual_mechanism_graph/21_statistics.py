"""
Stage 76 - Script 21: Rigorous Statistical Significance & Bootstrap Validation
Executes 5 non-parametric statistical tests across 10,000 iterations:
  1. 10,000 Mutation-level Bootstrap (95% CI for Delta SSE and Delta R^2)
  2. 10,000 Complex-cluster Bootstrap (accounting for intra-complex correlation)
  3. 10,000 Paired Permutation Test (exact exchangeability test)
  4. 93-Complex Non-Parametric Sign Test (Binomial test on complex win rate)
  5. 93-Complex Wilcoxon Signed-Rank Test
Outputs:
  results/stage76/STAGE76_BOOTSTRAP_RESULTS.csv
  results/stage76/stage76_statistical_tests.json
"""
import os
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

def main():
    print("=== Stage 76 - Step 21: Rigorous Statistical Validation (10,000 Iterations) ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Load Predictions
    df_pred = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")
    y_true = df_pred['y_true'].values
    y_s75 = df_pred['y_stage75'].values
    y_s76 = df_pred['y_stage76'].values
    complexes = df_pred['complex_id'].values
    
    sst = 1444.0118
    N = len(y_true)
    unique_complexes = np.unique(complexes)
    n_complexes = len(unique_complexes)
    
    se_s75 = (y_true - y_s75)**2
    se_s76 = (y_true - y_s76)**2
    diff_se = se_s76 - se_s75 # negative means Stage 76 is better
    
    observed_dsse = float(np.sum(diff_se))
    observed_dr2 = float(-observed_dsse / sst)
    
    print(f"  Observed Delta SSE vs Stage 75: {observed_dsse:+.4f}")
    print(f"  Observed Delta R²  vs Stage 75: {observed_dr2:+.6f}")
    
    rng = np.random.RandomState(42)
    n_boot = 10000
    
    # 2. 10,000 Mutation Bootstrap
    print("\n  1. Running 10,000 Mutation-Level Bootstrap...")
    mut_dsse = np.zeros(n_boot)
    mut_dr2 = np.zeros(n_boot)
    
    for b in range(n_boot):
        idx = rng.choice(N, size=N, replace=True)
        dsse_b = np.sum(diff_se[idx])
        mut_dsse[b] = dsse_b
        mut_dr2[b] = -dsse_b / sst
        
    ci_mut_dsse = [float(np.percentile(mut_dsse, 2.5)), float(np.percentile(mut_dsse, 97.5))]
    ci_mut_dr2 = [float(np.percentile(mut_dr2, 2.5)), float(np.percentile(mut_dr2, 97.5))]
    p_mut = float(np.mean(mut_dsse >= 0))
    print(f"    Mutation 95% CI Delta SSE: [{ci_mut_dsse[0]:+.4f}, {ci_mut_dsse[1]:+.4f}]")
    print(f"    Mutation 95% CI Delta R²:  [{ci_mut_dr2[0]:+.6f}, {ci_mut_dr2[1]:+.6f}] (p = {p_mut:.4f})")
    
    # 3. 10,000 Complex-Cluster Bootstrap
    print("\n  2. Running 10,000 Complex-Cluster Bootstrap...")
    # Precompute per-complex errors
    cmpx_diff = {c: np.sum(diff_se[complexes == c]) for c in unique_complexes}
    cmpx_diff_arr = np.array([cmpx_diff[c] for c in unique_complexes])
    
    clust_dsse = np.zeros(n_boot)
    clust_dr2 = np.zeros(n_boot)
    for b in range(n_boot):
        idx = rng.choice(n_complexes, size=n_complexes, replace=True)
        dsse_b = np.sum(cmpx_diff_arr[idx])
        clust_dsse[b] = dsse_b
        clust_dr2[b] = -dsse_b / sst
        
    ci_clust_dsse = [float(np.percentile(clust_dsse, 2.5)), float(np.percentile(clust_dsse, 97.5))]
    ci_clust_dr2 = [float(np.percentile(clust_dr2, 2.5)), float(np.percentile(clust_dr2, 97.5))]
    p_clust = float(np.mean(clust_dsse >= 0))
    print(f"    Cluster 95% CI Delta SSE:  [{ci_clust_dsse[0]:+.4f}, {ci_clust_dsse[1]:+.4f}]")
    print(f"    Cluster 95% CI Delta R²:   [{ci_clust_dr2[0]:+.6f}, {ci_clust_dr2[1]:+.6f}] (p = {p_clust:.4f})")
    
    # 4. 10,000 Paired Permutations
    print("\n  3. Running 10,000 Paired Permutation Test...")
    signs = rng.choice([-1.0, 1.0], size=(n_boot, N))
    perm_dsse = np.sum(np.abs(diff_se)[None, :] * signs, axis=1)
    p_perm = float(np.mean(perm_dsse <= observed_dsse))
    print(f"    Paired Permutation p-value: {p_perm:.6f}")
    
    # 5. 93-Complex Non-Parametric Sign Test
    print("\n  4. Running 93-Complex Non-Parametric Sign Test...")
    wins = int(np.sum(cmpx_diff_arr < -1e-5))
    losses = int(np.sum(cmpx_diff_arr > 1e-5))
    ties = int(n_complexes - wins - losses)
    res_sign = binomtest(wins, n=wins+losses, p=0.5, alternative='greater')
    p_sign = float(res_sign.pvalue)
    print(f"    93-Complex Win Rate: {wins}W / {losses}L / {ties}T (Win %: {wins/(wins+losses)*100:.1f}%)")
    print(f"    Sign Test p-value:   {p_sign:.6f} {'*' if p_sign < 0.05 else ''}")
    
    # 6. Wilcoxon Signed-Rank Test
    print("\n  5. Running Wilcoxon Signed-Rank Test...")
    w_stat, w_p = wilcoxon(cmpx_diff_arr, alternative='less')
    p_wilcoxon = float(w_p)
    print(f"    Wilcoxon W-stat:     {w_stat:.1f}, p-value = {p_wilcoxon:.6f} {'*' if p_wilcoxon < 0.05 else ''}")
    
    # 7. Save STAGE76_BOOTSTRAP_RESULTS.csv
    df_boot_csv = pd.DataFrame({
        "percentile": [0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 97.5, 99.0, 99.5],
        "mutation_bootstrap_delta_sse": [float(np.percentile(mut_dsse, p)) for p in [0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 97.5, 99.0, 99.5]],
        "mutation_bootstrap_delta_r2": [float(np.percentile(mut_dr2, p)) for p in [0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 97.5, 99.0, 99.5]],
        "cluster_bootstrap_delta_sse": [float(np.percentile(clust_dsse, p)) for p in [0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 97.5, 99.0, 99.5]],
        "cluster_bootstrap_delta_r2": [float(np.percentile(clust_dr2, p)) for p in [0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 97.5, 99.0, 99.5]]
    })
    out_csv = "results/stage76/STAGE76_BOOTSTRAP_RESULTS.csv"
    df_boot_csv.to_csv(out_csv, index=False)
    print(f"\n  Saved STAGE76_BOOTSTRAP_RESULTS.csv")
    
    # 8. Save JSON summary
    tests_summary = {
        "stage": 76,
        "n_samples": N,
        "n_complexes": n_complexes,
        "observed_delta_sse": observed_dsse,
        "observed_delta_r2": observed_dr2,
        "mutation_bootstrap": {
            "iterations": n_boot,
            "ci_95_delta_sse": ci_mut_dsse,
            "ci_95_delta_r2": ci_mut_dr2,
            "empirical_p_value": p_mut
        },
        "complex_cluster_bootstrap": {
            "iterations": n_boot,
            "ci_95_delta_sse": ci_clust_dsse,
            "ci_95_delta_r2": ci_clust_dr2,
            "empirical_p_value": p_clust
        },
        "paired_permutation": {
            "iterations": n_boot,
            "p_value": p_perm
        },
        "sign_test": {
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "win_rate_pct": float(wins / (wins + losses) * 100),
            "p_value": p_sign,
            "statistically_significant": bool(p_sign < 0.05)
        },
        "wilcoxon_signed_rank": {
            "statistic": float(w_stat),
            "p_value": p_wilcoxon,
            "statistically_significant": bool(p_wilcoxon < 0.05)
        }
    }
    
    out_json = "results/stage76/stage76_statistical_tests.json"
    with open(out_json, "w") as f:
        json.dump(tests_summary, f, indent=2)
    print(f"  Saved statistical tests summary to {out_json}")

if __name__ == "__main__":
    main()
