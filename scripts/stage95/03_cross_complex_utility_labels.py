"""
Stage 95 - Script 03: Cross-Complex Utility Labels & Meta-Dataset Assembly
Author: Antigravity AI
Date: October 2026

Mission:
Assemble the complex-level meta-training dataset:
1. Merge complex-level structure-only context features (STAGE95_COMPLEX_CONTEXT.parquet)
   with observed out-of-complex utilities (STAGE95_PSEUDO_TARGET_EPISODES.csv).
2. Define primary meta-targets:
   - Binary transfer success: z_C = I(U_C > 0)
   - Absolute utility: U_C = SSE_76,C - SSE_cand,C
   - Relative utility: R_C = U_C / (SSE_76,C + eps)
   - Within-complex mutation win rate: W_C
3. Analyze correlation structure between complex geometry/composition and transferability.
4. Export:
   - results/stage95/STAGE95_TRANSFERABILITY_META.csv
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

def main():
    print("=" * 80)
    print("STAGE 95 - STEP 03: CROSS-COMPLEX UTILITY LABELS & META-DATASET ASSEMBLY")
    print("=" * 80)
    
    context_path = "results/stage95/STAGE95_COMPLEX_CONTEXT.parquet"
    episodes_path = "results/stage95/STAGE95_PSEUDO_TARGET_EPISODES.csv"
    
    assert os.path.exists(context_path), f"Missing {context_path}"
    assert os.path.exists(episodes_path), f"Missing {episodes_path}"
    
    df_ctx = pd.read_parquet(context_path)
    df_epi = pd.read_csv(episodes_path)
    
    print(f"Context table: {df_ctx.shape}, Episodes table: {df_epi.shape}")
    
    # Merge on complex_id
    df_meta = pd.merge(df_ctx, df_epi, on=["complex_id", "pdb_id", "n_mutations"], how="inner")
    print(f"Merged meta-learning dataset: {df_meta.shape}")
    assert len(df_meta) == 258, f"Expected 258 complexes, got {len(df_meta)}"
    
    # Statistical Summary of Meta-Targets
    u_c = df_meta["utility_U_C"].values
    r_c = df_meta["rel_utility_R_C"].values
    w_c = df_meta["win_rate_W_C"].values
    z_c = df_meta["transfer_success_z_C"].values
    
    print("\n[META-TARGET DISTRIBUTION ACROSS 258 COMPLEXES]")
    print(f"  Transfer Success (U_C > 0): {np.sum(z_c == 1)} / {len(z_c)} ({np.mean(z_c)*100:.1f}%)")
    print(f"  Transfer Failure (U_C < 0): {np.sum(z_c == 0)} / {len(z_c)} ({np.mean(z_c == 0)*100:.1f}%)")
    print(f"  Absolute Utility U_C: Mean={np.mean(u_c):+.4f}, Median={np.median(u_c):+.4f}, Min={np.min(u_c):+.4f}, Max={np.max(u_c):+.4f}")
    print(f"  Relative Utility R_C: Mean={np.mean(r_c):+.4f}, Median={np.median(r_c):+.4f}, Min={np.min(r_c):+.4f}, Max={np.max(r_c):+.4f}")
    print(f"  Win Rate W_C:         Mean={np.mean(w_c)*100:.1f}%, Median={np.median(w_c)*100:.1f}%")
    
    # Feature Correlations with Transfer Success
    exclude_cols = [
        "complex_id", "pdb_id", "utility_U_C", "rel_utility_R_C", "win_rate_W_C",
        "transfer_success_z_C", "sse_stage76", "sse_candidate", "delta_sse"
    ]
    feature_candidates = [c for c in df_meta.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df_meta[c])]
    
    corrs = []
    for feat in feature_candidates:
        if df_meta[feat].std() > 1e-8:
            r_val, p_val = pearsonr(df_meta[feat], u_c)
            rho_val, p_rho = spearmanr(df_meta[feat], u_c)
            # Point biserial with z_c
            r_z, _ = pearsonr(df_meta[feat], z_c)
            corrs.append({
                "feature": feat,
                "corr_U_C": round(r_val, 4),
                "spearman_U_C": round(rho_val, 4),
                "corr_z_C": round(r_z, 4),
                "p_value": round(p_val, 5)
            })
            
    df_corrs = pd.DataFrame(corrs).sort_values(by="corr_z_C", ascending=False)
    print("\n[TOP STRUCTURAL CORRELATES OF COMPLEX TRANSFERABILITY]")
    print(df_corrs.head(10).to_string(index=False))
    print("\n[BOTTOM STRUCTURAL CORRELATES (TRANSFER INHIBITORS)]")
    print(df_corrs.tail(10).to_string(index=False))
    
    out_meta_path = "results/stage95/STAGE95_TRANSFERABILITY_META.csv"
    df_meta.to_csv(out_meta_path, index=False)
    print(f"\nSaved meta-learning table: {df_meta.shape} -> {out_meta_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
