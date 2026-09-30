"""
Stage 72 - Script 20: Rigorous Statistical Validation
Performs four comprehensive statistical tests on the benchmark results:
  1. 10,000 mutation-level bootstrap samples (95% CI for dSSE and dR2)
  2. 10,000 complex-cluster bootstrap samples (clustered error structure)
  3. 10,000 paired permutations (exact permutation p-value)
  4. 93-complex sign test & Wilcoxon signed-rank test
Outputs:
  results/stage72/STAGE72_BOOTSTRAP_RESULTS.csv
  results/stage72/stage72_statistical_tests.json
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

def main():
    print("=== Stage 72 - Step 20: Rigorous Statistical Validation ===")
    os.makedirs("results/stage72", exist_ok=True)
    
    df_pred = pd.read_csv("results/stage72/STAGE72_PREDICTIONS.csv")
    
    y_true = df_pred['y_true'].values
    y_s66 = df_pred['y_stage66'].values
    y_s72 = df_pred['y_stage72'].values
    complexes = df_pred['complex_id'].values
    
    N = len(y_true)
    SST = 1444.0118
    
    e66 = y_true - y_s66
    e72 = y_true - y_s72
    
    d_sq = e72**2 - e66**2 # negative means S72 has smaller squared error
    obs_dsse = float(np.sum(d_sq))
    obs_dr2 = float(-obs_dsse / SST)
    
    print(f"  Observed Benchmark dSSE: {obs_dsse:+8.4f} | dR2: {obs_dr2:+8.6f}")
    
    N_BOOT = 10000
    rng = np.random.RandomState(42)
    
    # 1. 10,000 Mutation-Level Bootstrap
    print("  Running 10,000 mutation-level bootstrap replicates...")
    boot_dsse_mut = np.zeros(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.randint(0, N, size=N)
        boot_dsse_mut[i] = np.sum(d_sq[idx])
        
    ci_mut_dsse = [float(np.percentile(boot_dsse_mut, 2.5)), float(np.percentile(boot_dsse_mut, 97.5))]
    ci_mut_dr2 = [-ci_mut_dsse[1] / SST, -ci_mut_dsse[0] / SST]
    p_val_mut = float(np.mean(boot_dsse_mut >= 0))
    
    # 2. 10,000 Complex-Cluster Bootstrap
    print("  Running 10,000 complex-cluster bootstrap replicates...")
    unique_c = np.unique(complexes)
    n_c = len(unique_c)
    
    # Precompute per-complex d_sq sums
    c_map = {}
    for c in unique_c:
        c_map[c] = np.sum(d_sq[complexes == c])
    c_dsq_array = np.array([c_map[c] for c in unique_c])
    
    boot_dsse_cluster = np.zeros(N_BOOT)
    for i in range(N_BOOT):
        idx_c = rng.randint(0, n_c, size=n_c)
        boot_dsse_cluster[i] = np.sum(c_dsq_array[idx_c])
        
    ci_cluster_dsse = [float(np.percentile(boot_dsse_cluster, 2.5)), float(np.percentile(boot_dsse_cluster, 97.5))]
    ci_cluster_dr2 = [-ci_cluster_dsse[1] / SST, -ci_cluster_dsse[0] / SST]
    p_val_cluster = float(np.mean(boot_dsse_cluster >= 0))
    
    # 3. 10,000 Paired Permutations
    print("  Running 10,000 paired permutation tests...")
    perm_dsse = np.zeros(N_BOOT)
    for i in range(N_BOOT):
        flips = rng.choice([-1.0, 1.0], size=N)
        perm_dsse[i] = np.sum(d_sq * flips)
        
    p_val_perm = float(np.mean(perm_dsse <= obs_dsse))
    
    # 4. 93-Complex Sign Test & Wilcoxon Signed-Rank Test
    c_sse_66 = np.array([np.sum(e66[complexes == c]**2) for c in unique_c])
    c_sse_72 = np.array([np.sum(e72[complexes == c]**2) for c in unique_c])
    
    c_diff = c_sse_72 - c_sse_66
    c_wins = int(np.sum(c_diff < -1e-5))
    c_losses = int(np.sum(c_diff > 1e-5))
    c_ties = int(np.sum(np.abs(c_diff) <= 1e-5))
    
    # Binomial sign test
    if c_wins + c_losses > 0:
        sign_test = binomtest(c_wins, c_wins + c_losses, p=0.5, alternative='greater')
        sign_p_value = float(sign_test.pvalue)
    else:
        sign_p_value = 1.0
        
    # Wilcoxon test
    if np.any(np.abs(c_diff) > 1e-5):
        w_res = wilcoxon(c_diff, alternative='less')
        wilcoxon_p_value = float(w_res.pvalue)
    else:
        wilcoxon_p_value = 1.0
        
    print(f"\n  Statistical Validation Results:")
    print(f"    Mutation Bootstrap 95% CI dSSE: [{ci_mut_dsse[0]:+.4f}, {ci_mut_dsse[1]:+.4f}] (p = {p_val_mut:.4f})")
    print(f"    Mutation Bootstrap 95% CI dR²:  [{ci_mut_dr2[0]:+.6f}, {ci_mut_dr2[1]:+.6f}]")
    print(f"    Cluster Bootstrap 95% CI dSSE:  [{ci_cluster_dsse[0]:+.4f}, {ci_cluster_dsse[1]:+.4f}] (p = {p_val_cluster:.4f})")
    print(f"    Cluster Bootstrap 95% CI dR²:   [{ci_cluster_dr2[0]:+.6f}, {ci_cluster_dr2[1]:+.6f}]")
    print(f"    Paired Permutation p-value:     p = {p_val_perm:.4f}")
    print(f"    93-Complex Sign Test:           {c_wins}W - {c_losses}L - {c_ties}T (p = {sign_p_value:.4f})")
    print(f"    Wilcoxon Signed-Rank Test:      p = {wilcoxon_p_value:.4f}\n")
    
    # Save bootstrap distribution sample
    df_boot_out = pd.DataFrame({
        "sample_id": np.arange(1000),
        "mutation_bootstrap_dSSE": boot_dsse_mut[:1000],
        "cluster_bootstrap_dSSE": boot_dsse_cluster[:1000],
        "permutation_dSSE": perm_dsse[:1000]
    })
    boot_csv = "results/stage72/STAGE72_BOOTSTRAP_RESULTS.csv"
    df_boot_out.to_csv(boot_csv, index=False)
    print(f"  Saved bootstrap results: {boot_csv}")
    
    stat_summary = {
        "observed_dSSE": obs_dsse,
        "observed_dR2": obs_dr2,
        "mutation_bootstrap": {
            "ci_95_dSSE": ci_mut_dsse,
            "ci_95_dR2": ci_mut_dr2,
            "p_value": p_val_mut
        },
        "cluster_bootstrap": {
            "ci_95_dSSE": ci_cluster_dsse,
            "ci_95_dR2": ci_cluster_dr2,
            "p_value": p_val_cluster
        },
        "permutation_test": {
            "p_value": p_val_perm
        },
        "sign_test": {
            "wins": c_wins,
            "losses": c_losses,
            "ties": c_ties,
            "p_value": sign_p_value
        },
        "wilcoxon_test": {
            "p_value": wilcoxon_p_value
        }
    }
    with open("results/stage72/stage72_statistical_tests.json", "w") as f:
        json.dump(stat_summary, f, indent=2)

if __name__ == "__main__":
    main()
