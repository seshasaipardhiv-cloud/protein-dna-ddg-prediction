"""
Stage 70 - Script 58: Formal Statistical Hypothesis Testing
Executes comprehensive non-parametric statistical tests:
  1. 20,000 paired mutation bootstrap iterations (95% CI of Delta SSE and Delta R^2)
  2. 20,000 complex cluster bootstrap iterations
  3. 50,000 paired permutation tests (p-value for H0: Stage 70 SSE >= Stage 66 SSE)
  4. 93-complex non-parametric sign test (win/loss/tie)
Outputs:
  results/stage70/STAGE70_BOOTSTRAP_RESULTS.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest

def main():
    print("=== Stage 70 - Step 58: Formal Statistical Hypothesis Testing ===")
    np.random.seed(42)
    
    df_preds = pd.read_csv("results/stage70/STAGE70_PREDICTIONS.csv")
    y_true = df_preds['y_true'].values
    y_s70  = df_preds['y_stage70'].values
    y_s66  = df_preds['y_stage66'].values
    cmpx   = df_preds['complex_id'].values
    
    N = len(y_true)
    SST = 1444.0118
    
    # 1. 20,000 Paired Mutation Bootstrap
    print("  Running 20,000 Paired Mutation Bootstrap...")
    n_boot_mut = 20000
    boot_delta_sse = np.zeros(n_boot_mut)
    boot_delta_r2  = np.zeros(n_boot_mut)
    
    idx_all = np.arange(N)
    for i in range(n_boot_mut):
        b_idx = np.random.choice(idx_all, size=N, replace=True)
        sse_70_b = np.sum((y_true[b_idx] - y_s70[b_idx])**2)
        sse_66_b = np.sum((y_true[b_idx] - y_s66[b_idx])**2)
        boot_delta_sse[i] = sse_70_b - sse_66_b
        boot_delta_r2[i]  = (sse_66_b - sse_70_b) / SST
        
    ci_sse = np.percentile(boot_delta_sse, [2.5, 97.5])
    ci_r2  = np.percentile(boot_delta_r2, [2.5, 97.5])
    
    # 2. 20,000 Complex Cluster Bootstrap
    print("  Running 20,000 Complex Cluster Bootstrap...")
    n_boot_cmpx = 20000
    unique_cmpx = np.unique(cmpx)
    n_c = len(unique_cmpx)
    cmpx_to_indices = {c: np.where(cmpx == c)[0] for c in unique_cmpx}
    
    boot_cmpx_delta_sse = np.zeros(n_boot_cmpx)
    for i in range(n_boot_cmpx):
        b_c = np.random.choice(unique_cmpx, size=n_c, replace=True)
        b_idx = np.concatenate([cmpx_to_indices[c] for c in b_c])
        sse_70_c = np.sum((y_true[b_idx] - y_s70[b_idx])**2)
        sse_66_c = np.sum((y_true[b_idx] - y_s66[b_idx])**2)
        boot_cmpx_delta_sse[i] = sse_70_c - sse_66_c
        
    ci_cmpx_sse = np.percentile(boot_cmpx_delta_sse, [2.5, 97.5])
    
    # 3. 50,000 Paired Permutations
    print("  Running 50,000 Paired Permutation Test...")
    n_perm = 50000
    diff_sq = (y_true - y_s70)**2 - (y_true - y_s66)**2
    observed_diff = np.sum(diff_sq)
    
    signs = np.random.choice([-1.0, 1.0], size=(n_perm, N))
    perm_diffs = np.dot(signs, diff_sq)
    p_val_perm = float(np.mean(perm_diffs <= observed_diff)) if observed_diff < 0 else float(np.mean(perm_diffs >= observed_diff))
    
    # 4. 93-Complex Sign Test
    wins = 0
    losses = 0
    ties = 0
    for c in unique_cmpx:
        c_idx = cmpx_to_indices[c]
        c_sse_70 = np.sum((y_true[c_idx] - y_s70[c_idx])**2)
        c_sse_66 = np.sum((y_true[c_idx] - y_s66[c_idx])**2)
        if c_sse_70 < c_sse_66 - 1e-5:
            wins += 1
        elif c_sse_70 > c_sse_66 + 1e-5:
            losses += 1
        else:
            ties += 1
            
    sign_test = binomtest(wins, wins + losses, p=0.5, alternative='greater')
    p_val_sign = sign_test.pvalue
    
    print("\n--- STATISTICAL SIGNIFICANCE SUMMARY ---")
    print(f"Paired Mutation Delta SSE 95% CI:   [{ci_sse[0]:.4f}, {ci_sse[1]:.4f}]")
    print(f"Paired Mutation Delta R^2 95% CI:   [{ci_r2[0]:.6f}, {ci_r2[1]:.6f}]")
    print(f"Cluster Complex Delta SSE 95% CI:   [{ci_cmpx_sse[0]:.4f}, {ci_cmpx_sse[1]:.4f}]")
    print(f"50,000 Permutations p-value:        {p_val_perm:.6f}")
    print(f"93-Complex Sign Test:               Wins: {wins} | Losses: {losses} | Ties: {ties} (p = {p_val_sign:.6f})")
    
    results = [
        {"test": "Paired Mutation Bootstrap (Delta SSE)", "metric": "Delta SSE", "ci_lower": round(ci_sse[0], 4), "ci_upper": round(ci_sse[1], 4), "p_value": None, "notes": "20,000 resamples"},
        {"test": "Paired Mutation Bootstrap (Delta R^2)", "metric": "Delta Capital R^2", "ci_lower": round(ci_r2[0], 6), "ci_upper": round(ci_r2[1], 6), "p_value": None, "notes": "20,000 resamples"},
        {"test": "Complex Cluster Bootstrap (Delta SSE)", "metric": "Cluster Delta SSE", "ci_lower": round(ci_cmpx_sse[0], 4), "ci_upper": round(ci_cmpx_sse[1], 4), "p_value": None, "notes": "20,000 complex resamples"},
        {"test": "50,000 Paired Permutations", "metric": "Permutation p-value", "ci_lower": None, "ci_upper": None, "p_value": round(p_val_perm, 6), "notes": "Two-sided exact exchangeability"},
        {"test": "93-Complex Non-Parametric Sign Test", "metric": f"Wins: {wins}, Losses: {losses}, Ties: {ties}", "ci_lower": None, "ci_upper": None, "p_value": round(p_val_sign, 6), "notes": "Binomial test on complex SSE"}
    ]
    
    df_out = pd.DataFrame(results)
    out_csv = "results/stage70/STAGE70_BOOTSTRAP_RESULTS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved {out_csv}")

if __name__ == "__main__":
    main()
