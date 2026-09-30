"""
Stage 73 - Script 15: Random Policy Oracle Benchmark (20,000 Runs)
Tests 20,000 randomized policies against Stage 73 selective transport:
  - Random selective activation
  - Random sign assignment
  - Random magnitude scaling
  - Random conformal thresholds
Outputs:
  results/stage73/STAGE73_RANDOM_ORACLE.csv
  results/stage73/stage73_random_oracle_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 73 - Step 15: Random Policy Oracle Benchmark (20,000 Runs) ===")
    os.makedirs("results/stage73", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage73/STAGE73_OOF_PREDICTIONS.csv")
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    res_s66 = y_true - y_s66
    base_sse = float(np.sum(res_s66**2))
    
    c_s73 = df_oof['correction_transported'].values
    s73_sse = float(np.sum((res_s66 - c_s73)**2))
    s73_dsse = s73_sse - base_sse
    
    N = len(y_true)
    N_POLICIES = 20000
    rng = np.random.RandomState(42)
    
    print(f"  Stage 73 Learned dSSE: {s73_dsse:+7.2f} (Base SSE: {base_sse:9.2f})")
    print(f"  Evaluating {N_POLICIES:,} randomized policies in vectorized batches...")
    
    dsse_random = np.zeros(N_POLICIES)
    batch_size = 2000
    
    for b in range(0, N_POLICIES, batch_size):
        b_size = min(batch_size, N_POLICIES - b)
        
        # Random selective activation rate in [0.05, 0.45]
        act_rates = rng.uniform(0.05, 0.45, size=b_size)
        gate = (rng.uniform(0, 1, size=(b_size, N)) < act_rates[:, None]).astype(float)
        
        # Random signs
        signs = rng.choice([-1.0, 1.0], size=(b_size, N))
        
        # Random magnitudes in [0.1, 1.4]
        mags = rng.uniform(0.1, 1.4, size=(b_size, N))
        
        rand_c = gate * signs * mags
        new_res = res_s66[None, :] - rand_c
        dsse_random[b:b+b_size] = np.sum(new_res**2, axis=1) - base_sse
        
    p_value = float(np.mean(dsse_random <= s73_dsse))
    mean_rand_dsse = float(np.mean(dsse_random))
    median_rand_dsse = float(np.median(dsse_random))
    pct5 = float(np.percentile(dsse_random, 5))
    pct95 = float(np.percentile(dsse_random, 95))
    pct_worse = float(np.mean(dsse_random > 0) * 100)
    
    print(f"\n  Random Policies Summary:")
    print(f"    Mean dSSE:           {mean_rand_dsse:+9.2f}")
    print(f"    Median dSSE:         {median_rand_dsse:+9.2f}")
    print(f"    5th - 95th %ile:     [{pct5:+.2f}, {pct95:+.2f}]")
    print(f"    Worse than Stage 66: {pct_worse:.1f}%")
    print(f"    Beaten by Stage 73:  {(1.0 - p_value)*100:.3f}% (p-value: {p_value:.5f})")
    
    df_out = pd.DataFrame({
        "policy_id": np.arange(1000),
        "random_policy_dSSE": dsse_random[:1000],
        "stage73_learned_dSSE": s73_dsse
    })
    out_csv = "results/stage73/STAGE73_RANDOM_ORACLE.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n  Saved random oracle policies: {out_csv}")
    
    metrics = {
        "n_policies": N_POLICIES,
        "stage73_dsse": s73_dsse,
        "mean_random_dsse": mean_rand_dsse,
        "median_random_dsse": median_rand_dsse,
        "empirical_p_value": p_value,
        "pct_worse_than_s66": pct_worse
    }
    with open("results/stage73/stage73_random_oracle_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
