"""
Stage 73 - Script 19: Statistical Validation & Bootstrap Analysis
Conducts four rigorous statistical hypothesis tests on the benchmark results:
  1. 10,000 mutation-level bootstrap samples (95% CI for dSSE and dR2)
  2. 10,000 complex-cluster bootstrap samples (inter-complex error clustering)
  3. 10,000 paired permutation tests (exchangeability under null hypothesis)
  4. 93-complex Binomial sign test & Wilcoxon signed-rank test
Outputs:
  results/stage73/STAGE73_BOOTSTRAP_RESULTS.csv
  results/stage73/stage73_statistical_tests.json
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

def main():
    print("=== Stage 73 - Step 19: Statistical Validation & Bootstrap Analysis ===")
    os.makedirs("results/stage73", exist_ok=True)
    
    df_pred = pd.read_csv("results/stage73/STAGE73_PREDICTIONS.csv")
    
    y_true = df_pred['y_true'].values
    y_s66 = df_pred['y_stage66'].values
    y_s73 = df_pred['y_stage73'].values
    complexes = df_pred['complex_id'].values
    unique_c = np.unique(complexes)
    
    N = len(y_true)
    SST = 1444.0118
    
    e66 = y_true - y_s66
    e73 = y_true - y_s73
    d_sq = e73**2 - e66**2 # negative means Stage 73 is better
    
    obs_dsse = float(np.sum(d_sq))
    obs_dr2 = float(-obs_dsse / SST)
    
    print(f"  Observed Benchmark dSSE: {obs_dsse:+8.4f} | dR²: {obs_dr2:+8.6f}")
    
    N_BOOT = 10000
    rng = np.random.RandomState(42)
    
    # 1. 10,000 Mutation Bootstrap
    print("  Running 10,000 mutation bootstrap replicates...")
    boot_mut = np.zeros(N_BOOT)
    for i in range(N_BOOT):
        boot_idx = rng.randint(0, N, size=N)
        boot_mut[i] = np.sum(d_sq[boot_idx])
        
    ci_mut_dsse = [float(np.percentile(boot_mut, 2.5)), float(np.percentile(boot_mut, 97.5))]
    ci_mut_dr2 = [-ci_mut_dsse[1] / SST, -ci_mut_dsse[0] / SST]
    p_mut = float(np.mean(boot_mut >= 0))
    
    # 2. 10,000 Complex-Cluster Bootstrap
    print("  Running 10,000 complex-cluster bootstrap replicates...")
    n_c = len(unique_c)
    c_dsq = np.array([np.sum(d_sq[complexes == c]) for c in unique_c])
    
    boot_clust = np.zeros(N_BOOT)
    for i in range(N_BOOT):
        c_idx = rng.randint(0, n_c, size=n_c)
        boot_clust[i] = np.sum(c_dsq[c_idx])
        
    ci_clust_dsse = [float(np.percentile(boot_clust, 2.5)), float(np.percentile(boot_clust, 97.5))]
    ci_clust_dr2 = [-ci_clust_dsse[1] / SST, -ci_clust_dsse[0] / SST]
    p_clust = float(np.mean(boot_clust >= 0))
    
    # 3. 10,000 Paired Permutations
    print("  Running 10,000 paired permutation tests...")
    perm_dsse = np.zeros(N_BOOT)
    for i in range(N_BOOT):
        flips = rng.choice([-1.0, 1.0], size=N)
        perm_dsse[i] = np.sum(d_sq * flips)
    p_perm = float(np.mean(perm_dsse <= obs_dsse))
    
    # 4. 93-Complex Sign Test & Wilcoxon Signed-Rank Test
    c_diff = np.array([np.sum(e73[complexes == c]**2) - np.sum(e66[complexes == c]**2) for c in unique_c])
    c_wins = int(np.sum(c_diff < -1e-5))
    c_losses = int(np.sum(c_diff > 1e-5))
    c_ties = int(np.sum(np.abs(c_diff) <= 1e-5))
    
    sign_test = binomtest(c_wins, c_wins + c_losses, p=0.5, alternative='greater')
    sign_p = float(sign_test.pvalue)
    
    if np.any(np.abs(c_diff) > 1e-5):
        w_test = wilcoxon(c_diff, alternative='less')
        w_p = float(w_test.pvalue)
    else:
        w_p = 1.0
        
    print(f"\n  Statistical Summary:")
    print(f"    Mutation Bootstrap 95% CI dSSE: [{ci_mut_dsse[0]:+.4f}, {ci_mut_dsse[1]:+.4f}] (p = {p_mut:.4f})")
    print(f"    Mutation Bootstrap 95% CI dR²:  [{ci_mut_dr2[0]:+.6f}, {ci_mut_dr2[1]:+.6f}]")
    print(f"    Cluster Bootstrap 95% CI dSSE:  [{ci_clust_dsse[0]:+.4f}, {ci_clust_dsse[1]:+.4f}] (p = {p_clust:.4f})")
    print(f"    Cluster Bootstrap 95% CI dR²:   [{ci_clust_dr2[0]:+.6f}, {ci_clust_dr2[1]:+.6f}]")
    print(f"    Paired Permutation p-value:     p = {p_perm:.4f}")
    print(f"    93-Complex Sign Test:           {c_wins}W - {c_losses}L - {c_ties}T (p = {sign_p:.4f})")
    print(f"    Wilcoxon Signed-Rank Test:      p = {w_p:.4f}\n")
    
    df_boot_out = pd.DataFrame({
        "sample_id": np.arange(1000),
        "mutation_bootstrap_dSSE": boot_mut[:1000],
        "cluster_bootstrap_dSSE": boot_clust[:1000],
        "permutation_dSSE": perm_dsse[:1000]
    })
    boot_csv = "results/stage73/STAGE73_BOOTSTRAP_RESULTS.csv"
    df_boot_out.to_csv(boot_csv, index=False)
    print(f"  Saved bootstrap distributions: {boot_csv}")
    
    summary = {
        "observed_dSSE": obs_dsse,
        "observed_dR2": obs_dr2,
        "mutation_bootstrap": {
            "ci_95_dSSE": ci_mut_dsse,
            "ci_95_dR2": ci_mut_dr2,
            "p_value": p_mut
        },
        "cluster_bootstrap": {
            "ci_95_dSSE": ci_clust_dsse,
            "ci_95_dR2": ci_clust_dr2,
            "p_value": p_clust
        },
        "permutation_test": {
            "p_value": p_perm
        },
        "sign_test": {
            "wins": c_wins,
            "losses": c_losses,
            "ties": c_ties,
            "p_value": sign_p
        },
        "wilcoxon_test": {
            "p_value": w_p
        }
    }
    with open("results/stage73/stage73_statistical_tests.json", "w") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
