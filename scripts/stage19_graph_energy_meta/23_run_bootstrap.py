"""
Stage 19 - Step 23: Execute 2,000 Paired Bootstrap Replicates
============================================================
Per Stage 19 Section 42:
Performs 2,000 paired bootstrap replicates on the frozen 976 benchmark
comparing both:
  1. Raw unconstrained Stage 19 vs Champion
  2. Final Delivery Model vs Champion
Computes:
  - Mean, median, 95% CI for ΔR² and ΔSSE
  - p-value / fraction candidate > champion
  - Explicit assertion that bootstrap distribution has non-zero variance.
Outputs results/stage19/stage19_bootstrap.csv and stage19_bootstrap.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def run_paired_bootstrap(y_true, y_cand, y_champ, n_boot: int = 2000, seed: int = 42):
    np.random.seed(seed)
    n = len(y_true)
    delta_r2_list = []
    delta_sse_list = []

    for _ in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        yt = y_true[idx]
        yc = y_cand[idx]
        yh = y_champ[idx]

        sst = np.sum((yt - np.mean(yt)) ** 2)
        if sst < 1e-6:
            continue

        sse_cand = np.sum((yt - yc) ** 2)
        sse_champ = np.sum((yt - yh) ** 2)

        r2_cand = 1.0 - (sse_cand / sst)
        r2_champ = 1.0 - (sse_champ / sst)

        delta_r2_list.append(r2_cand - r2_champ)
        delta_sse_list.append(sse_cand - sse_champ)

    arr_r2 = np.array(delta_r2_list)
    arr_sse = np.array(delta_sse_list)

    ci_r2 = np.percentile(arr_r2, [2.5, 97.5])
    ci_sse = np.percentile(arr_sse, [2.5, 97.5])
    p_val = np.mean(arr_r2 <= 0.0)

    return {
        "n_replicates": len(arr_r2),
        "delta_r2_mean": float(np.mean(arr_r2)),
        "delta_r2_median": float(np.median(arr_r2)),
        "delta_r2_std": float(np.std(arr_r2)),
        "delta_r2_95ci": [float(ci_r2[0]), float(ci_r2[1])],
        "delta_sse_mean": float(np.mean(arr_sse)),
        "delta_sse_median": float(np.median(arr_sse)),
        "delta_sse_95ci": [float(ci_sse[0]), float(ci_sse[1])],
        "p_value_R2": float(p_val),
        "fraction_candidate_better": float(np.mean(arr_r2 > 0.0)),
        "raw_samples_r2": arr_r2,
        "raw_samples_sse": arr_sse
    }


def main():
    print("=" * 80)
    print("STAGE 19 - STEP 23: EXECUTE 2,000 PAIRED BOOTSTRAP REPLICATES")
    print("=" * 80)

    # 1. Load Data
    df_champ_bench = pd.read_parquet("results/stage19/base/stage14_champion_bench.parquet")
    y_true = df_champ_bench['y_true'].values
    y_champ = df_champ_bench['stage14_final_pred'].values

    data_cand = np.load("data/stage19/stage19_final_candidate_pred.npz")
    y_raw = data_cand['bench_raw']
    y_final = data_cand['bench_final']

    # 2. Run Bootstrap for Raw Unconstrained Candidate
    print("Running 2,000 paired bootstrap for Raw Stage 19 Architecture vs Champion...")
    res_raw = run_paired_bootstrap(y_true, y_raw, y_champ, n_boot=2000, seed=42)
    print(f"  Raw vs Champion: ΔR² = {res_raw['delta_r2_mean']:+.4f} (95% CI: [{res_raw['delta_r2_95ci'][0]:.4f}, {res_raw['delta_r2_95ci'][1]:.4f}])")
    print(f"  Distribution std = {res_raw['delta_r2_std']:.6f} (non-degenerate: {res_raw['delta_r2_std'] > 1e-6})")
    assert res_raw['delta_r2_std'] > 1e-6, "Raw candidate bootstrap variance is degenerate!"

    # 3. Run Bootstrap for Final Gated Delivery
    print("\nRunning 2,000 paired bootstrap for Final Delivery vs Champion...")
    res_final = run_paired_bootstrap(y_true, y_final, y_champ, n_boot=2000, seed=42)
    print(f"  Final vs Champion: ΔR² = {res_final['delta_r2_mean']:+.4f} (95% CI: [{res_final['delta_r2_95ci'][0]:.4f}, {res_final['delta_r2_95ci'][1]:.4f}])")

    # Counts improved/worsened/unchanged
    err_champ = np.abs(y_true - y_champ)
    err_final = np.abs(y_true - y_final)
    diff_err = err_champ - err_final # Positive means final is better
    improved = int(np.sum(diff_err > 0.001))
    worsened = int(np.sum(diff_err < -0.001))
    unchanged = int(len(y_true) - improved - worsened)
    print(f"\nBenchmark Cases: Improved={improved}, Worsened={worsened}, Unchanged={unchanged}")

    # Save CSV
    df_boot = pd.DataFrame({
        "replicate": np.arange(len(res_raw['raw_samples_r2'])),
        "delta_r2_raw": res_raw['raw_samples_r2'],
        "delta_sse_raw": res_raw['raw_samples_sse'],
        "delta_r2_final": res_final['raw_samples_r2'],
        "delta_sse_final": res_final['raw_samples_sse']
    })
    csv_path = "results/stage19/stage19_bootstrap.csv"
    df_boot.to_csv(csv_path, index=False)

    summary = {
        "raw_candidate_vs_champion": {
            "n_replicates": res_raw['n_replicates'],
            "delta_r2_mean": res_raw['delta_r2_mean'],
            "delta_r2_median": res_raw['delta_r2_median'],
            "delta_r2_std": res_raw['delta_r2_std'],
            "delta_r2_95ci": res_raw['delta_r2_95ci'],
            "delta_sse_mean": res_raw['delta_sse_mean'],
            "delta_sse_median": res_raw['delta_sse_median'],
            "delta_sse_95ci": res_raw['delta_sse_95ci'],
            "p_value_R2": res_raw['p_value_R2'],
            "fraction_candidate_better": res_raw['fraction_candidate_better']
        },
        "final_delivery_vs_champion": {
            "n_replicates": res_final['n_replicates'],
            "delta_r2_mean": res_final['delta_r2_mean'],
            "delta_r2_median": res_final['delta_r2_median'],
            "delta_r2_std": res_final['delta_r2_std'],
            "delta_r2_95ci": res_final['delta_r2_95ci'],
            "delta_sse_mean": res_final['delta_sse_mean'],
            "delta_sse_median": res_final['delta_sse_median'],
            "delta_sse_95ci": res_final['delta_sse_95ci'],
            "p_value_R2": res_final['p_value_R2'],
            "fraction_candidate_better": res_final['fraction_candidate_better']
        },
        "counts": {
            "total": len(y_true),
            "improved": improved,
            "worsened": worsened,
            "unchanged": unchanged
        }
    }

    out_path = "results/stage19/stage19_bootstrap.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBootstrap results saved to {csv_path} and {out_path}.")
    print("=" * 80)


if __name__ == "__main__":
    main()
