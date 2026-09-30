"""
Stage 63 - Script 18: Build Stage 62 Residual Landscape
Combines Landscape A (experimental ddG ordering s_A) and Landscape B (Stage 62 residual ordering s_B):
  s_joint = s_A + lambda * s_B
learning lambda strictly via nested cross-validation across development folds.
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge

def main():
    print("=== Stage 63 - Step 18: Build Stage 62 Residual Landscape ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    diff_df = pd.read_csv("results/stage63/stage63_graph_diffusion.csv")
    res_df = pd.read_csv("results/stage63/stage63_residual_ranking.csv")
    
    s_A = diff_df['S_diffused_opt'].values
    s_B = res_df['s_residual_rank'].values
    y_true = nodes_df['y_true'].values
    e_62 = nodes_df['e_62'].values
    folds = nodes_df['fold'].values
    N = len(y_true)
    
    oof_s_joint = np.zeros(N)
    lambda_list = []
    
    for f in sorted(np.unique(folds)):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        
        # Fit lambda predicting true target or residual from [s_A, s_B]
        # Ridge regression without intercept
        X_tr = np.column_stack([s_A[tr], s_B[tr]])
        X_va = np.column_stack([s_A[va], s_B[va]])
        
        m = Ridge(alpha=10.0, fit_intercept=False, random_state=42)
        m.fit(X_tr, y_true[tr])
        
        # Normalized lambda: ratio of weight_B to weight_A
        w_A, w_B = m.coef_[0], m.coef_[1]
        lam = w_B / (abs(w_A) + 1e-4)
        lambda_list.append(lam)
        
        oof_s_joint[va] = m.predict(X_va)
        
    mean_lambda = float(np.mean(lambda_list))
    print(f"Optimal cross-validated lambda: {mean_lambda:.4f}")
    corr_joint = float(np.corrcoef(oof_s_joint, y_true)[0, 1])
    corr_res = float(np.corrcoef(oof_s_joint - s_A, e_62)[0, 1])
    print(f"Joint landscape correlation with ddG: {corr_joint:.4f}")
    print(f"Joint residual increment correlation with e_62: {corr_res:.4f}")
    
    out_df = pd.DataFrame({
        'mutation_id': nodes_df['node_id'].values,
        'complex_id': nodes_df['complex_id'].values,
        'mutation': nodes_df['mutation'].values,
        'fold': folds,
        'y_true': y_true,
        'e_62': e_62,
        's_A_ddg': s_A,
        's_B_residual': s_B,
        's_joint': oof_s_joint
    })
    
    out_path = "results/stage63/stage63_joint_landscape.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved joint landscape results to {out_path} ({out_df.shape})")

if __name__ == "__main__":
    main()
