"""
Stage 22 - Step 25: Run Alpha Landscape & Structure Analysis
============================================================
Analyzes:
  1. Var(alpha_i): Is alpha truly adaptive or essentially constant?
  2. Correlation of alpha with pairwise confidence, margin, novelty, and champion uncertainty
  3. Physical interpretation of learned contextual shrinkage
Saves results/stage22/stage22_alpha_analysis.json and stage22_alpha_predictions.csv.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 25: RUN ALPHA LANDSCAPE & STRUCTURE ANALYSIS")
    print("=" * 80)

    # 1. Load data
    data_c = np.load("data/stage22/oof_adaptive_alpha_dataset.npz")
    C_bench = data_c['C_bench']
    feat_names = list(data_c['feature_names'])

    pred_data = np.load("data/stage22/stage22_final_predictions.npz")
    alpha_adapt = pred_data['alpha_adapt']

    var_alpha = float(np.var(alpha_adapt))
    std_alpha = float(np.std(alpha_adapt))
    mean_alpha = float(np.mean(alpha_adapt))

    print(f"Learned Alpha Structure Statistics (N={len(alpha_adapt)}):")
    print(f"  Mean Alpha   : {mean_alpha:.4f}")
    print(f"  Variance     : {var_alpha:.6f}")
    print(f"  Std Dev      : {std_alpha:.4f}")
    print(f"  Min / Max    : {float(np.min(alpha_adapt)):.4f} / {float(np.max(alpha_adapt)):.4f}")

    # 2. Correlations with individual context features
    corrs = []
    for j, name in enumerate(feat_names):
        col = C_bench[:, j]
        r_p = float(np.corrcoef(col, alpha_adapt)[0, 1])
        r_s, p_s = spearmanr(col, alpha_adapt)
        corrs.append({
            "feature": name,
            "pearson_r": r_p,
            "spearman_r": float(r_s),
            "p_value": float(p_s)
        })

    # Sort by absolute Pearson r
    corrs.sort(key=lambda x: abs(x['pearson_r']), reverse=True)
    print("\nTop Contextual Drivers of Adaptive Alpha:")
    for c in corrs[:8]:
        print(f"  {c['feature']:<25} : r = {c['pearson_r']:+.4f} (Spearman: {c['spearman_r']:+.4f})")

    # 3. Save alpha predictions CSV
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_alpha = pd.DataFrame({
        "mutation": df_bench.get('mutation_canonical', df_bench.get('mutation_id', 'MUT')),
        "pdb": df_bench.get('pdb_id', df_bench.get('complex_id', 'PDB')),
        "alpha_learned": alpha_adapt,
        "deviation_from_015": alpha_adapt - 0.15
    })
    df_alpha.to_csv("results/stage22/stage22_alpha_predictions.csv", index=False)

    analysis_res = {
        "mean_alpha": mean_alpha,
        "var_alpha": var_alpha,
        "std_alpha": std_alpha,
        "has_meaningful_variance": var_alpha > 1e-4,
        "feature_correlations": corrs
    }

    with open("results/stage22/stage22_alpha_analysis.json", "w") as fp:
        json.dump(analysis_res, fp, indent=2)

    print("Alpha landscape analysis completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
