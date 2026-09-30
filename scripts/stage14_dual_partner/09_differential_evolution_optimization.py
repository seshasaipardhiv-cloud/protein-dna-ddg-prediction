"""
Stage 14 - Step 09: Differential Evolution Ensemble Optimization
================================================================
Per Stage 14 Requirement 7:
  Optimizes ensemble weights using Differential Evolution:
    y_hat = sum_i w_i * y_hat_i
    subject to: w_i >= 0 and sum_i w_i = 1
  
  CRITICAL LEAKAGE INVARIANT:
    - Optimization is performed STRICTLY on training OOF SSE.
    - Zero benchmark labels are used or exposed.
  
  Integrates 23 independent candidate experts:
    - 18 specialized PNBACE XGBoost experts (Step 07)
    - 4 core dual-partner experts (Protein, DNA, Interface, JointTopo - Step 08)
    - 1 DeepPNI relational graph expert (Step 04)

Outputs:
  results/stage14/de_optimized_oof_predictions.parquet
  results/stage14/de_optimized_bench_predictions.parquet
  results/stage14/de_optimization_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from scipy.special import softmax

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def main():
    print("=" * 80)
    print("STAGE 14 - STEP 09: DIFFERENTIAL EVOLUTION ENSEMBLE OPTIMIZATION")
    print("=" * 80)

    # 1. Load predictions
    df_pnbace_oof = pd.read_parquet("results/stage14/pnbace_expert_oof_predictions.parquet")
    df_pnbace_bm = pd.read_parquet("results/stage14/pnbace_expert_bench_predictions.parquet")

    df_dual_oof = pd.read_parquet("results/stage14/dual_partner_expert_oof.parquet")
    df_dual_bm = pd.read_parquet("results/stage14/dual_partner_expert_bench.parquet")

    df_gnn_oof = pd.read_parquet("results/stage14/deeppni_oof_predictions.parquet")
    df_gnn_bm = pd.read_parquet("results/stage14/deeppni_bench_predictions.parquet")

    y_train = df_pnbace_oof['y_true'].values.astype(np.float64)
    y_bench = df_pnbace_bm['y_true'].values.astype(np.float64)

    # 2. Assemble candidate matrix
    # 18 PNBACE experts
    pnbace_cols = [c for c in df_pnbace_oof.columns if c.startswith('exp_')]
    # 4 Dual experts
    dual_cols = ['pred_protein', 'pred_dna', 'pred_interface', 'pred_joint_topo']

    expert_names = pnbace_cols + dual_cols + ['deeppni_gnn']
    K = len(expert_names)
    print(f"Assembling ensemble matrix from {K} independent candidate experts...")

    P_oof_list = [df_pnbace_oof[c].values.astype(np.float64) for c in pnbace_cols]
    P_oof_list += [df_dual_oof[c].values.astype(np.float64) for c in dual_cols]
    P_oof_list.append(df_gnn_oof['deeppni_pred'].values.astype(np.float64))
    P_oof = np.column_stack(P_oof_list)  # (850, K)

    P_bm_list = [df_pnbace_bm[c].values.astype(np.float64) for c in pnbace_cols]
    P_bm_list += [df_dual_bm[c].values.astype(np.float64) for c in dual_cols]
    P_bm_list.append(df_gnn_bm['deeppni_pred'].values.astype(np.float64))
    P_bm = np.column_stack(P_bm_list)   # (976, K)

    # 3. Define Differential Evolution objective on Training OOF SSE
    print("\nRunning Differential Evolution optimization on Training OOF SSE...")
    print(f"Objective: Minimize sum((y_train - sum_i w_i * y_hat_i)^2)")
    print(f"Constraints: w_i >= 0, sum_i w_i = 1 (via softmax reparameterization)")

    def oof_sse_objective(theta):
        weights = softmax(theta)
        pred = P_oof @ weights
        sse = np.sum((y_train - pred) ** 2)
        return sse

    # Bounds for theta in [-3, 3]
    bounds = [(-3.0, 3.0) for _ in range(K)]

    # Initial guess favoring top performing protein and interface experts
    theta_init = np.zeros(K, dtype=np.float64)
    # Set higher prior on ProteinExpert and top steric/solvation experts
    prot_idx = expert_names.index('pred_protein')
    theta_init[prot_idx] = 1.5

    res = differential_evolution(
        oof_sse_objective,
        bounds=bounds,
        maxiter=120,
        popsize=15,
        tol=1e-5,
        mutation=(0.5, 1.0),
        recombination=0.7,
        seed=42,
        disp=False
    )

    optimal_theta = res.x
    optimal_weights = softmax(optimal_theta)
    min_oof_sse = float(res.fun)

    print(f"\nOptimization Completed in {res.nfev} evaluations!")
    print(f"Optimal Training OOF SSE: {min_oof_sse:.4f}")

    # Top contributing weights
    sorted_idx = np.argsort(-optimal_weights)
    print("\nTop Contributing Experts by DE Weight:")
    for rank, idx in enumerate(sorted_idx[:8]):
        print(f"  {rank+1:02d}. {expert_names[idx]:28s}: weight = {optimal_weights[idx]:.4f} ({optimal_weights[idx]*100:.1f}%)")

    # 4. Generate Predictions
    pred_de_oof = P_oof @ optimal_weights
    pred_de_bm = P_bm @ optimal_weights

    # Compute metrics
    m_de_oof = compute_metrics(y_train, pred_de_oof)
    m_de_bm = compute_metrics(y_bench, pred_de_bm)

    sse_bm = float(np.sum((y_bench - pred_de_bm) ** 2))
    sst_bm = float(np.sum((y_bench - np.mean(y_bench)) ** 2))

    print("\nDifferential-Evolution Optimized Ensemble Performance:")
    print(f"  OOF R²:        {m_de_oof['R2']:.4f}  (r = {m_de_oof['r']:.4f})")
    print(f"  Benchmark R²:  {m_de_bm['R2']:.4f}  (r = {m_de_bm['r']:.4f}, SSE = {sse_bm:.4f}, SST = {sst_bm:.4f})")

    # Save outputs
    df_oof_out = pd.DataFrame({
        'mutation_id': df_pnbace_oof['mutation_id'].values,
        'y_true': y_train,
        'de_ensemble_pred': pred_de_oof
    })
    df_bm_out = pd.DataFrame({
        'mutation_id': df_pnbace_bm['mutation_id'].values,
        'y_true': y_bench,
        'de_ensemble_pred': pred_de_bm
    })

    df_oof_out.to_parquet("results/stage14/de_optimized_oof_predictions.parquet", index=False)
    df_bm_out.to_parquet("results/stage14/de_optimized_bench_predictions.parquet", index=False)

    summary = {
        "n_experts": K,
        "optimal_weights": {expert_names[i]: float(optimal_weights[i]) for i in range(K)},
        "oof_metrics": {k: float(v) for k, v in m_de_oof.items()},
        "bench_metrics": {k: float(v) for k, v in m_de_bm.items()},
        "benchmark_sse": sse_bm,
        "benchmark_sst": sst_bm
    }

    with open("results/stage14/de_optimization_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    print("Saved DE-optimized ensemble predictions and summary.")
    print("=" * 80)


if __name__ == '__main__':
    main()
