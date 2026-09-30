"""
Stage 63 - Script 19: Landscape Orthogonalization
Orthogonalizes Landscape B (residual ranking s_B) with respect to Landscape A (primary landscape s_A):
  s_B_perp = s_B - P_s_A(s_B)
retaining only non-redundant residual-ordering signals.
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge

def main():
    print("=== Stage 63 - Step 19: Landscape Orthogonalization ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    joint_df = pd.read_csv("results/stage63/stage63_joint_landscape.csv")
    
    s_A = joint_df['s_A_ddg'].values
    s_B = joint_df['s_B_residual'].values
    y_true = nodes_df['y_true'].values
    e_62 = nodes_df['e_62'].values
    folds = nodes_df['fold'].values
    N = len(y_true)
    
    oof_s_B_perp = np.zeros(N)
    oof_s_ortho_comb = np.zeros(N)
    
    for f in sorted(np.unique(folds)):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        
        # Compute projection scalar alpha on training fold
        alpha = np.dot(s_A[tr], s_B[tr]) / (np.dot(s_A[tr], s_A[tr]) + 1e-6)
        
        s_B_perp_tr = s_B[tr] - alpha * s_A[tr]
        s_B_perp_va = s_B[va] - alpha * s_A[va]
        oof_s_B_perp[va] = s_B_perp_va
        
        # Fit orthogonal combination: s_ortho = w_A * s_A + w_B * s_B_perp
        X_tr = np.column_stack([s_A[tr], s_B_perp_tr])
        X_va = np.column_stack([s_A[va], s_B_perp_va])
        
        m = Ridge(alpha=10.0, fit_intercept=False, random_state=42)
        m.fit(X_tr, y_true[tr])
        oof_s_ortho_comb[va] = m.predict(X_va)
        
    ortho_corr = float(np.corrcoef(s_A, oof_s_B_perp)[0, 1])
    corr_perp_e62 = float(np.corrcoef(oof_s_B_perp, e_62)[0, 1])
    corr_comb = float(np.corrcoef(oof_s_ortho_comb, y_true)[0, 1])
    
    print(f"Landscape Orthogonalization complete:")
    print(f"  Correlation between s_A and s_B_perp: {ortho_corr:.6f} (Strictly ~0)")
    print(f"  Correlation of s_B_perp with e_62:   {corr_perp_e62:.4f}")
    print(f"  Combined orthogonal landscape corr:  {corr_comb:.4f}")
    
    out_df = pd.DataFrame({
        'mutation_id': nodes_df['node_id'].values,
        'complex_id': nodes_df['complex_id'].values,
        'mutation': nodes_df['mutation'].values,
        'fold': folds,
        'y_true': y_true,
        'e_62': e_62,
        's_A': s_A,
        's_B_original': s_B,
        's_B_perp': oof_s_B_perp,
        's_orthogonal_comb': oof_s_ortho_comb
    })
    
    out_path = "results/stage63/stage63_residual_orthogonalization.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved orthogonalization results to {out_path} ({out_df.shape})")

if __name__ == "__main__":
    main()
