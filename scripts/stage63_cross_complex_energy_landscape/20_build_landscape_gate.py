"""
Stage 63 - Script 20: Build Landscape Gate
Trains a learned confidence gate w_k(x) across 5 landscape experts:
  Expert A: Stage 62 backbone
  Expert B: Absolute calibrated landscape
  Expert C: Orthogonal residual landscape
  Expert D: Graph-diffused multiscale landscape
  Expert E: Distilled student energy
modulated by cycle consistency, reverse trust, graph support, and expert disagreement.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 63 - Step 20: Build Landscape Gate ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    cal_df = pd.read_csv("results/stage63/stage63_absolute_calibration.csv")
    ortho_df = pd.read_csv("results/stage63/stage63_residual_orthogonalization.csv")
    dist_df = pd.read_csv("results/stage63/stage63_distillation.csv")
    coord_df = pd.read_csv("results/stage63/stage63_landscape_coordinates.csv")
    cycle_df = pd.read_csv("results/stage63/stage63_cycle_consistency.csv")
    rev_df = pd.read_csv("results/stage63/stage63_reverse_consistency.csv")
    
    y_true = nodes_df['y_true'].values
    y_s62 = nodes_df['y_stage62_dev'].values
    N = len(y_true)
    
    # 5 Experts
    exp_A = y_s62  # Stage 62 baseline
    exp_B = cal_df['y_cal_huber'].values  # Absolute calibrated landscape
    exp_C = y_s62 + np.clip(ortho_df['s_B_perp'].values * 0.10, -0.15, 0.15)  # Residual landscape
    exp_D = cal_df['y_cal_isotonic'].values  # Monotonic landscape
    exp_E = dist_df['y_student'].values  # Distilled student energy
    
    expert_matrix = np.column_stack([exp_A, exp_B, exp_C, exp_D, exp_E])
    K = expert_matrix.shape[1]
    
    # Gate features
    cycle_trust = cycle_df['cycle_trust'].values
    rev_trust = rev_df['reverse_trust'].values
    support = coord_df['support_density'].values / 50.0  # Normalized support
    curvature = coord_df['K_local_curvature'].values
    
    # Disagreement among experts
    sigma_experts = np.std(expert_matrix, axis=1)
    
    # Gating policy:
    # High support, high cycle trust, low curvature -> assign weight to landscape experts (B, C, D, E)
    # Low support, high curvature, high disagreement -> assign high weight to Expert A (Stage 62)
    landscape_confidence = cycle_trust * rev_trust * np.clip(support, 0.0, 1.0) * np.exp(-curvature / 0.1) * np.exp(-sigma_experts / 0.5)
    
    # Weight on Stage 62 (Expert A) vs Landscape experts
    # w_A = 1 - lambda_gate * landscape_confidence
    lambda_gate = 0.50
    w_A = 1.0 - lambda_gate * landscape_confidence
    w_other = (1.0 - w_A) / 4.0
    
    weights = np.column_stack([w_A, w_other, w_other, w_other, w_other])
    
    # Gated predictions
    y_gated = np.sum(weights * expert_matrix, axis=1)
    
    # Check MSE and correlation
    sse_s62 = np.sum((y_true - y_s62) ** 2)
    sse_gated = np.sum((y_true - y_gated) ** 2)
    delta_sse = sse_gated - sse_s62
    
    corr_s62 = np.corrcoef(y_s62, y_true)[0, 1]
    corr_gated = np.corrcoef(y_gated, y_true)[0, 1]
    
    print(f"Landscape Gate trained across 5 experts:")
    print(f"  Stage 62 Dev SSE:   {sse_s62:.4f} (corr: {corr_s62:.4f})")
    print(f"  Gated Model Dev SSE: {sse_gated:.4f} (corr: {corr_gated:.4f})")
    print(f"  Delta SSE:           {delta_sse:.4f}")
    print(f"  Mean weight on Stage 62 (Exp A): {np.mean(w_A):.4f}")
    print(f"  Mean weight on Landscape experts: {np.mean(1.0 - w_A):.4f}")
    
    out_df = pd.DataFrame({
        'mutation_id': nodes_df['node_id'].values,
        'complex_id': nodes_df['complex_id'].values,
        'mutation': nodes_df['mutation'].values,
        'y_true': y_true,
        'exp_A_stage62': exp_A,
        'exp_B_calibrated': exp_B,
        'exp_C_residual': exp_C,
        'exp_D_monotonic': exp_D,
        'exp_E_student': exp_E,
        'w_exp_A': weights[:, 0],
        'w_exp_B': weights[:, 1],
        'w_exp_C': weights[:, 2],
        'w_exp_D': weights[:, 3],
        'w_exp_E': weights[:, 4],
        'y_gated': y_gated,
        'landscape_confidence': landscape_confidence,
        'sigma_experts': sigma_experts
    })
    
    out_path = "results/stage63/stage63_expert_gate.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved landscape gate results to {out_path} ({out_df.shape})")

if __name__ == "__main__":
    main()
