"""
Stage 68 - Script 44: Rigorous Statistical Significance Battery
Executes the full statistical validation protocol on the official benchmark:
  1. 20,000 paired mutation bootstrap trials
  2. 20,000 complex-clustered bootstrap trials
  3. 50,000 paired permutation tests
  4. 93-complex sign test & win rate
Outputs:
  results/stage68/STAGE68_BOOTSTRAP_RESULTS.csv
  results/stage68/stage68_statistical_summary.json
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest

def main():
    print("=== Stage 68 - Step 44: Rigorous Statistical Significance Battery ===")
    np.random.seed(42)
    
    df_pred = pd.read_csv("results/stage68/STAGE68_PREDICTIONS.csv")
    y_true = df_pred['y_true'].values
    y_s66  = df_pred['y_stage66'].values
    y_s68  = df_pred['y_stage68'].values
    cmpx   = df_pred['complex_id'].values
    
    SST = 1444.0118
    N = len(y_true)
    
    # 1. 20,000 Paired Mutation Bootstrap
    print("  Running 20,000 paired mutation bootstrap trials...")
    B_mut = 20000
    boot_indices = np.random.randint(0, N, size=(B_mut, N))
    
    diff_66_sq = (y_true - y_s66)**2
    diff_68_sq = (y_true - y_s68)**2
    
    boot_sse_66 = np.sum(diff_66_sq[boot_indices], axis=1)
    boot_sse_68 = np.sum(diff_68_sq[boot_indices], axis=1)
    
    delta_sse_mut = boot_sse_68 - boot_sse_66
    delta_r2_mut  = -(delta_sse_mut / SST)
    
    ci_delta_r2_mut = np.percentile(delta_r2_mut, [2.5, 97.5])
    ci_delta_sse_mut = np.percentile(delta_sse_mut, [2.5, 97.5])
    p_boot_mut = float(np.mean(delta_sse_mut >= 0))
    
    # 2. 20,000 Complex-Clustered Bootstrap
    print("  Running 20,000 complex-clustered bootstrap trials...")
    B_cmpx = 20000
    unique_cmpx = np.unique(cmpx)
    n_c = len(unique_cmpx)
    cmpx_to_indices = {c: np.where(cmpx == c)[0] for c in unique_cmpx}
    
    # Precompute per-complex sums
    c_sse_66 = np.array([np.sum(diff_66_sq[cmpx_to_indices[c]]) for c in unique_cmpx])
    c_sse_68 = np.array([np.sum(diff_68_sq[cmpx_to_indices[c]]) for c in unique_cmpx])
    
    sampled_c_idx = np.random.randint(0, n_c, size=(B_cmpx, n_c))
    boot_c_sse_66 = np.sum(c_sse_66[sampled_c_idx], axis=1)
    boot_c_sse_68 = np.sum(c_sse_68[sampled_c_idx], axis=1)
    
    delta_sse_cmpx = boot_c_sse_68 - boot_c_sse_66
    delta_r2_cmpx  = -(delta_sse_cmpx / SST)
    
    ci_delta_r2_cmpx = np.percentile(delta_r2_cmpx, [2.5, 97.5])
    ci_delta_sse_cmpx = np.percentile(delta_sse_cmpx, [2.5, 97.5])
    p_boot_cmpx = float(np.mean(delta_sse_cmpx >= 0))
    
    # 3. 50,000 Paired Permutations
    print("  Running 50,000 paired permutation trials...")
    P_perm = 50000
    d_sq = diff_68_sq - diff_66_sq
    obs_delta = float(np.sum(d_sq))
    
    # Random sign flips
    flips = np.random.choice([-1.0, 1.0], size=(P_perm, N)).astype(np.float32)
    perm_deltas = np.dot(flips, d_sq)
    p_perm = float(np.mean(perm_deltas <= obs_delta))
    
    # 4. 93-Complex Sign Test
    print("  Evaluating 93-complex sign test...")
    complex_wins = 0
    complex_losses = 0
    complex_ties = 0
    
    for c in unique_cmpx:
        idx = cmpx_to_indices[c]
        sse_66_c = np.sum(diff_66_sq[idx])
        sse_68_c = np.sum(diff_68_sq[idx])
        if sse_68_c < sse_66_c - 1e-6:
            complex_wins += 1
        elif sse_68_c > sse_66_c + 1e-6:
            complex_losses += 1
        else:
            complex_ties += 1
            
    active_tests = complex_wins + complex_losses
    res_binom = binomtest(complex_wins, active_tests, p=0.5, alternative='greater') if active_tests > 0 else None
    p_sign = float(res_binom.pvalue) if res_binom else 1.0
    win_rate = (complex_wins / n_c) * 100.0
    
    print("\n" + "="*80)
    print("STATISTICAL INFERENCE SUMMARY (STAGE 68 vs STAGE 66)")
    print("="*80)
    print(f"Paired Mutation Bootstrap (20k):     ΔR² 95% CI: [{ci_delta_r2_mut[0]:+.6f}, {ci_delta_r2_mut[1]:+.6f}] (p = {p_boot_mut:.6f})")
    print(f"Complex-Clustered Bootstrap (20k):   ΔR² 95% CI: [{ci_delta_r2_cmpx[0]:+.6f}, {ci_delta_r2_cmpx[1]:+.6f}] (p = {p_boot_cmpx:.6f})")
    print(f"Paired Permutation Test (50k):       p-value = {p_perm:.6f}")
    print(f"93-Complex Sign Test:                Wins: {complex_wins}, Losses: {complex_losses}, Ties: {complex_ties} (Win Rate: {win_rate:.2f}%, p = {p_sign:.6f})")
    print("="*80)
    
    # Save bootstrap distribution records
    df_boot_out = pd.DataFrame({
        'trial': np.arange(1, B_mut + 1),
        'mutation_boot_delta_r2': delta_r2_mut,
        'complex_boot_delta_r2': delta_r2_cmpx
    })
    out_csv = "results/stage68/STAGE68_BOOTSTRAP_RESULTS.csv"
    df_boot_out.to_csv(out_csv, index=False)
    
    stat_summary = {
        "mutation_bootstrap_20k": {
            "delta_r2_mean": float(np.mean(delta_r2_mut)),
            "delta_r2_ci_95": [float(ci_delta_r2_mut[0]), float(ci_delta_r2_mut[1])],
            "delta_sse_ci_95": [float(ci_delta_sse_mut[0]), float(ci_delta_sse_mut[1])],
            "p_value": p_boot_mut
        },
        "complex_bootstrap_20k": {
            "delta_r2_mean": float(np.mean(delta_r2_cmpx)),
            "delta_r2_ci_95": [float(ci_delta_r2_cmpx[0]), float(ci_delta_r2_cmpx[1])],
            "delta_sse_ci_95": [float(ci_delta_sse_cmpx[0]), float(ci_delta_sse_cmpx[1])],
            "p_value": p_boot_cmpx
        },
        "paired_permutation_50k": {
            "p_value": p_perm,
            "observed_delta_sse": obs_delta
        },
        "complex_sign_test": {
            "wins": complex_wins,
            "losses": complex_losses,
            "ties": complex_ties,
            "win_rate_pct": win_rate,
            "p_value": p_sign
        }
    }
    with open("results/stage68/stage68_statistical_summary.json", "w") as f:
        json.dump(stat_summary, f, indent=2)
        
    print(f"  Saved STAGE68_BOOTSTRAP_RESULTS.csv and stage68_statistical_summary.json")

if __name__ == "__main__":
    main()
