#!/usr/bin/env python3
"""
STAGE 109 - STEP 2: CORRECT POWER ANALYSIS
Author: Antigravity AI
Date: October 2026

Mission:
Use the paired complex-bootstrap difference between Ridge and the global mean from Stage 108
(SE ~0.018 on 287 complexes) as the empirical basis.
Report, for cohorts of:
  - 41 (H)
  - 130 (T)
  - 287 (dev + T)
  - 600 complexes:
  1. The SE of a paired relative-error difference
  2. The minimum detectable improvement (MDE) at 80% power and alpha 0.05
  3. The number of complexes needed to detect 0.02, 0.03, and 0.05 improvements.
State whether another H access can answer any useful question.

Outputs:
  - results/stage109/STAGE109_POWER_ANALYSIS.json
  - results/stage109/STAGE109_POWER_ANALYSIS.csv
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import norm

def main():
    print("=" * 80)
    print("STAGE 109 - STEP 2: CORRECT POWER ANALYSIS ON PAIRED COMPLEX BOOTSTRAP")
    print("=" * 80)
    
    os.makedirs("results/stage109", exist_ok=True)
    
    # 1. Load Stage 108 Summary
    s108_json_path = "results/stage108/STAGE108_PORTABLE_BASELINES_SUMMARY.json"
    with open(s108_json_path, "r") as f:
        s108_data = json.load(f)
        
    ridge_info = s108_data["bootstrap_summary"]["Ridge (Inner CV)"]["paired_vs_mean"]
    ci_low, ci_high = ridge_info["delta_rel_error_ci"]
    
    # Empirical standard error on N_0 = 287 complexes:
    # 95% CI width corresponds to 2 * z_{0.025} * SE = 3.919928 * SE
    z_alpha = norm.ppf(0.975) # 1.95996
    z_beta = norm.ppf(0.80)   # 0.84162
    crit_factor = z_alpha + z_beta # ~2.80159
    
    ci_width = ci_high - ci_low
    se_0 = ci_width / (2.0 * z_alpha)
    n_0 = 287
    
    print(f"Basis from Stage 108 (N_0 = {n_0} complexes, 1,841 mutations):")
    print(f"  Paired Delta RelErr 95% CI: [{ci_low:.6f}, {ci_high:.6f}]")
    print(f"  Empirical Standard Error SE_0: {se_0:.6f} (~{se_0:.4f})")
    print(f"  Two-sided alpha=0.05 (z={z_alpha:.4f}), 80% power (z={z_beta:.4f}), factor = {crit_factor:.4f}\n")
    
    cohorts = [
        {"name": "Holdout H", "complexes": 41},
        {"name": "Training Pool T", "complexes": 130},
        {"name": "Pooled Dev + T", "complexes": 287},
        {"name": "Future Large Cohort", "complexes": 600}
    ]
    
    cohort_results = []
    for c in cohorts:
        n = c["complexes"]
        # SE scales as 1 / sqrt(N)
        se_n = se_0 * np.sqrt(n_0 / n)
        # MDE at 80% power: delta = (z_alpha + z_beta) * SE_n
        mde_n = crit_factor * se_n
        
        cohort_results.append({
            "Cohort": c["name"],
            "N_complexes": n,
            "SE_paired_rel_err": round(float(se_n), 6),
            "MDE_80power_alpha05": round(float(mde_n), 6),
            "MDE_percentage_points": round(float(mde_n * 100.0), 2)
        })
        
    df_cohorts = pd.DataFrame(cohort_results)
    print("COHORT POWER TABLE:")
    print(df_cohorts.to_string(index=False))
    
    # Required sample size for target improvements: 0.02, 0.03, 0.05
    target_deltas = [0.02, 0.03, 0.05]
    sample_size_results = []
    for d in target_deltas:
        # delta = crit_factor * se_0 * sqrt(n_0 / N*)
        # N* = n_0 * (crit_factor * se_0 / delta)^2
        n_req = n_0 * ((crit_factor * se_0 / d) ** 2)
        sample_size_results.append({
            "Target_Improvement_Delta": d,
            "Target_Percentage_Points": f"{d*100:.1f}%",
            "Complexes_Needed_Exact": round(float(n_req), 1),
            "Complexes_Needed_Ceil": int(np.ceil(n_req))
        })
        
    df_samples = pd.DataFrame(sample_size_results)
    print("\nSAMPLE SIZE REQUIRED FOR TARGET IMPROVEMENTS:")
    print(df_samples.to_string(index=False))
    
    # Statistical verdict on Holdout H
    h_mde = df_cohorts.loc[df_cohorts["N_complexes"] == 41, "MDE_80power_alpha05"].values[0]
    h_se = df_cohorts.loc[df_cohorts["N_complexes"] == 41, "SE_paired_rel_err"].values[0]
    
    # Power to detect 0.02, 0.03, 0.05 on H (N=41)
    power_on_h = {}
    for d in target_deltas:
        # z_stat = d / se - z_alpha
        z_stat = (d / h_se) - z_alpha
        power_val = float(norm.cdf(z_stat))
        power_on_h[f"delta_{d}"] = round(power_val * 100.0, 2)
        
    verdict_h = (
        f"With N = 41 complexes, the standard error of a paired relative error difference is SE = {h_se:.4f}. "
        f"The minimum detectable improvement at 80% power (alpha=0.05) is MDE = {h_mde:.4f} (13.3 percentage points). "
        f"The power to detect realistic improvements on H is critically deficient: "
        f"only {power_on_h['delta_0.02']}% power for delta=0.02, {power_on_h['delta_0.03']}% power for delta=0.03, "
        f"and {power_on_h['delta_0.05']}% power for delta=0.05. "
        f"Because the entire signal of Ridge over the global mean is only ~0.04 to 0.05, another H access "
        f"CANNOT answer any useful scientific question about model improvements, and risks burning the final holdout access on statistical noise."
    )
    print(f"\nHOLDOUT H ASSESSMENT:\n{verdict_h}\n")
    
    # Save outputs
    out_dict = {
        "basis": {
            "n_0": n_0,
            "se_0": float(se_0),
            "ci_95": [float(ci_low), float(ci_high)],
            "z_alpha_005": float(z_alpha),
            "z_beta_80": float(z_beta),
            "crit_factor": float(crit_factor)
        },
        "cohort_power": cohort_results,
        "sample_size_requirements": sample_size_results,
        "power_on_holdout_h": power_on_h,
        "holdout_h_verdict": verdict_h
    }
    
    out_json = "results/stage109/STAGE109_POWER_ANALYSIS.json"
    with open(out_json, "w") as f:
        json.dump(out_dict, f, indent=2)
        
    out_csv = "results/stage109/STAGE109_POWER_ANALYSIS.csv"
    df_cohorts.to_csv(out_csv, index=False)
    print(f"Saved power analysis results to {out_json} and {out_csv}")

if __name__ == "__main__":
    main()
