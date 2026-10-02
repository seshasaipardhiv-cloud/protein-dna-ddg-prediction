"""
Stage 94 - Script 09: Stage 76 OOF Prior Integration & Additive Verification
Author: Antigravity AI
Date: October 2026

Mission:
Verifies that Stage 76 serves strictly as an untouched frozen prior:
y_94 = y_76 + c_mechanism
Confirms that whenever action == BASE, y_94 == y_76 exactly (c_i = 0.0).
Computes residual properties and prior fidelity metrics.
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 94 - STEP 09: STAGE 76 OOF PRIOR INTEGRATION")
    print("=" * 80)
    
    in_path = "results/stage94/stage94_defer_decisions.parquet"
    assert os.path.exists(in_path)
    df = pd.read_parquet(in_path)
    
    # 1. Prior Fidelity Check
    base_mask = df["action"] == "BASE"
    assert np.all(df.loc[base_mask, "final_correction"] == 0.0), "Base action must have zero correction!"
    assert np.all(df.loc[base_mask, "y_stage94"] == df.loc[base_mask, "y_stage76"]), "Base action must match Stage 76 exactly!"
    print(f"[VERIFIED] Prior fidelity holds strictly across all {int(base_mask.sum())} deferred mutations.")
    
    # 2. Correction distribution
    corr_vals = df.loc[~base_mask, "final_correction"].values
    print("Mechanism Correction Distribution (Active Corrections):")
    print(f"  Count: {len(corr_vals)}")
    print(f"  Mean:  {np.mean(corr_vals):+.4f}")
    print(f"  Std:   {np.std(corr_vals):.4f}")
    print(f"  Min:   {np.min(corr_vals):+.4f}")
    print(f"  Max:   {np.max(corr_vals):+.4f}")
    print(f"  P10:   {np.percentile(corr_vals, 10):+.4f}, P90: {np.percentile(corr_vals, 90):+.4f}")
    
    # 3. Save prior summary
    summary = {
        "total_mutations": len(df),
        "deferred_count": int(base_mask.sum()),
        "corrected_count": int((~base_mask).sum()),
        "correction_mean": float(np.mean(corr_vals)),
        "correction_std": float(np.std(corr_vals)),
        "correction_min": float(np.min(corr_vals)),
        "correction_max": float(np.max(corr_vals))
    }
    with open("results/stage94/stage94_prior_fidelity.json", "w") as f:
        json.dump(summary, f, indent=2)
        
    print("Prior verification complete.")
    print("=" * 80)

if __name__ == "__main__":
    main()
