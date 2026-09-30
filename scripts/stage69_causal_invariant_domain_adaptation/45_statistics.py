"""
Stage 69 - Script 45: Rigorous Statistical Significance Battery
Executes the full statistical validation protocol on the official benchmark:
  1. 20,000 paired mutation bootstrap trials
  2. 20,000 complex-clustered bootstrap trials
  3. 50,000 paired permutation tests
  4. 93-complex sign test & win rate
Outputs:
  results/stage69/STAGE69_BOOTSTRAP_RESULTS.csv
  results/stage69/stage69_statistical_summary.json
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest

def main():
    print("=== Stage 69 - Step 45: Rigorous Statistical Significance Battery ===")
    np.random.seed(42)
    
    df_pred = pd.read_csv("results/stage69/STAGE69_PREDICTIONS.csv")
    y_true = df_pred['y_true'].values
    y_s66  = df_pred['y_stage66'].values
    y_s69  = df_pred['y_stage69'].values
    cmpx   = df_pred['complex_id'].values
    
    SST = 1444.0118
    N = len(y_true)
    
    # 1. 20,000 Paired Mutation Bootstrap
    print("  Running 20,000 paired mutation bootstrap trials...")
    B_mut = 20000
    boot_indices = np.random.randint(0, N, size=(B_mut, N))
    
    diff_66_sq = (y_true - y_s66)**2
    diff_69_sq = (y_true - y_s69)**2
    
    boot_sse_66 = np.sum(diff_66_sq[boot_indices], axis=1)
    boot_sse_69 = np.sum(diff_69_sq[boot_indices], axis=1)
    
    delta_sse_mut = boot_sse_69 - boot_sse_66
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
    c_sse_69 = np.array([np.sum(diff_69_sq[cmpx_to_indices[c]]) for c in unique_cmpx])
    
    sampled_c_idx = np.random.randint(0, n_c, size=(B_cmpx, n_c))
    boot_c_sse_66 = np.sum(c_sse_66[sampled_c_idx], axis=1)
    boot_c_sse_69 = np.sum(c_sse_69[sampled_c_idx], axis=1)
    
    delta_sse_cmpx = boot_c_sse_69 - boot_c_sse_66
    delta_r2_cmpx  = -(delta_sse_cmpx / SST)
    
    ci_delta_r2_cmpx = np.percentile(delta_r2_cmpx, [2.5, 97.5])
    ci_delta_sse_cmpx = np.percentile(delta_sse_cmpx, [2.5, 97.5])
    p_boot_cmpx = float(np.mean(delta_sse_cmpx >= 0))
    
    # 3. 50,000 Paired Permutations
    print("  Running 50,000 paired permutation trials...")
    P_trials = 50000
    obs_diff = np.sum(diff_69_sq) - np.sum(diff_66_sq)
    
    d_sq = diff_69_sq - diff_66_sq
    # Random sign flips: +1 or -1 with p=0.5
    # Process in chunks of 10,000 to conserve memory
    perm_count = 0
    chunk_size = 10000
    for _ in range(P_trials // chunk_size):
        signs = np.random.choice([-1.0, 1.0], size=(chunk_size, N))
        perm_deltas = np.sum(signs * d_sq, axis=1)
        perm_count += np.sum(perm_deltas <= obs_diff)
        
    p_perm = float(perm_count / P_trials)
    
    # 4. 93-Complex Sign Test
    print("  Running 93-complex sign test...")
    cmpx_wins = np.sum(c_sse_69 < c_sse_66)
    cmpx_losses = np.sum(c_sse_69 > c_sse_66)
    cmpx_ties = np.sum(c_sse_69 == c_sse_66)
    
    sign_test = binomtest(k=cmpx_wins, n=cmpx_wins + cmpx_losses, p=0.5, alternative='greater')
    p_sign = float(sign_test.pvalue)
    
    print("\n" + "="*75)
    print("STATISTICAL INFERENCE SUMMARY (STAGE 69 vs STAGE 66 CHAMPION)")
    print("="*75)
    print(f"  Paired Mutation Bootstrap (20,000 trials):")
    print(f"    Delta SSE 95% CI : [{ci_delta_sse_mut[0]:+.4f}, {ci_delta_sse_mut[1]:+.4f}]")
    print(f"    Delta R^2 95% CI : [{ci_delta_r2_mut[0]:+.6f}, {ci_delta_r2_mut[1]:+.6f}]")
    print(f"    p-value (SSE >= 0): {p_boot_mut:.6f}")
    print()
    print(f"  Complex-Clustered Bootstrap (20,000 trials):")
    print(f"    Delta SSE 95% CI : [{ci_delta_sse_cmpx[0]:+.4f}, {ci_delta_sse_cmpx[1]:+.4f}]")
    print(f"    Delta R^2 95% CI : [{ci_delta_r2_cmpx[0]:+.6f}, {ci_delta_r2_cmpx[1]:+.6f}]")
    print(f"    p-value (SSE >= 0): {p_boot_cmpx:.6f}")
    print()
    print(f"  Paired Permutation Test (50,000 trials):")
    print(f"    Observed Delta SSE: {obs_diff:+.4f}")
    print(f"    p-value          : {p_perm:.6f}")
    print()
    print(f"  93-Complex Sign Test:")
    print(f"    Wins / Losses / Ties : {cmpx_wins} / {cmpx_losses} / {cmpx_ties} ({cmpx_wins/n_c*100:.1f}%)")
    print(f"    Sign Test p-value    : {p_sign:.6f}")
    print("="*75)
    
    # Save CSV
    df_boot = pd.DataFrame([{
        'test': 'paired_mutation_bootstrap',
        'n_trials': B_mut,
        'delta_sse_mean': float(np.mean(delta_sse_mut)),
        'ci_delta_sse_2.5': float(ci_delta_sse_mut[0]),
        'ci_delta_sse_97.5': float(ci_delta_sse_mut[1]),
        'delta_r2_mean': float(np.mean(delta_r2_mut)),
        'ci_delta_r2_2.5': float(ci_delta_r2_mut[0]),
        'ci_delta_r2_97.5': float(ci_delta_r2_mut[1]),
        'p_value': p_boot_mut
    }, {
        'test': 'complex_clustered_bootstrap',
        'n_trials': B_cmpx,
        'delta_sse_mean': float(np.mean(delta_sse_cmpx)),
        'ci_delta_sse_2.5': float(ci_delta_sse_cmpx[0]),
        'ci_delta_sse_97.5': float(ci_delta_sse_cmpx[1]),
        'delta_r2_mean': float(np.mean(delta_r2_cmpx)),
        'ci_delta_r2_2.5': float(ci_delta_r2_cmpx[0]),
        'ci_delta_r2_97.5': float(ci_delta_r2_cmpx[1]),
        'p_value': p_boot_cmpx
    }, {
        'test': 'paired_permutation',
        'n_trials': P_trials,
        'delta_sse_mean': obs_diff,
        'ci_delta_sse_2.5': None,
        'ci_delta_sse_97.5': None,
        'delta_r2_mean': -(obs_diff / SST),
        'ci_delta_r2_2.5': None,
        'ci_delta_r2_97.5': None,
        'p_value': p_perm
    }, {
        'test': '93_complex_sign_test',
        'n_trials': n_c,
        'delta_sse_mean': None,
        'ci_delta_sse_2.5': None,
        'ci_delta_sse_97.5': None,
        'delta_r2_mean': None,
        'ci_delta_r2_2.5': None,
        'ci_delta_r2_97.5': None,
        'p_value': p_sign
    }])
    
    out_csv = "results/stage69/STAGE69_BOOTSTRAP_RESULTS.csv"
    df_boot.to_csv(out_csv, index=False)
    
    out_json = "results/stage69/stage69_statistical_summary.json"
    with open(out_json, "w") as f:
        json.dump({
            "obs_delta_sse": obs_diff,
            "ci_delta_sse_mut": list(ci_delta_sse_mut),
            "ci_delta_sse_cmpx": list(ci_delta_sse_cmpx),
            "ci_delta_r2_mut": list(ci_delta_r2_mut),
            "ci_delta_r2_cmpx": list(ci_delta_r2_cmpx),
            "p_boot_mut": p_boot_mut,
            "p_boot_cmpx": p_boot_cmpx,
            "p_perm": p_perm,
            "cmpx_wins": int(cmpx_wins),
            "cmpx_losses": int(cmpx_losses),
            "p_sign": p_sign
        }, f, indent=2)
        
    print(f"\n  Saved {out_csv}")
    print(f"  Saved {out_json}")

if __name__ == "__main__":
    main()
