"""
Stage 74 - Script 10: Relative-to-Absolute Graph Laplacian Anchoring
Reconstructs absolute mutation corrections c_i from pairwise relative differences r_ij
and single-mutation prior c_prior, anchored to Stage 66 via regularized graph Laplacian consensus:
  (L_w + lambda * I) c = b_flow + lambda * c_prior
Outputs:
  results/stage74/stage74_anchoring_metrics.json
  results/stage74/stage74_c_anchored_dev.npy
  results/stage74/stage74_c_anchored_bench.npy
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

def solve_graph_laplacian_consensus(N_samples, complexes, df_pairs, c_prior, reg_lambda=0.5):
    """
    Solves (L_w + lambda * I) c = b_flow + lambda * c_prior per complex.
    """
    c_out = np.copy(c_prior)
    unique_complexes = np.unique(complexes)
    
    # Map each global sample index to its complex-local index
    for c in unique_complexes:
        idxs = np.where(complexes == c)[0]
        K = len(idxs)
        if K <= 1:
            continue
            
        c_pairs = df_pairs[df_pairs['complex_id'] == c]
        if len(c_pairs) == 0:
            continue
            
        local_map = {global_i: local_i for local_i, global_i in enumerate(idxs)}
        
        # Build Laplacian and flow vector
        L_w = np.zeros((K, K))
        b_flow = np.zeros(K)
        
        for _, row in c_pairs.iterrows():
            g_i = int(row['idx_i'])
            g_j = int(row['idx_j'])
            if g_i not in local_map or g_j not in local_map:
                continue
            u = local_map[g_i]
            v = local_map[g_j]
            
            r_val = float(row.get('predicted_pairwise_residual', row.get('r_oof_pred', 0.0)))
            # Edge weight based on sign confidence and feature distance
            conf = float(row.get('sign_confidence', 0.8))
            dist = float(row.get('feat_dist', 1.0))
            w = max(0.05, conf * np.exp(-dist / 3.0))
            
            # Pair: r_val ~ c_u - c_v
            L_w[u, u] += w
            L_w[v, v] += w
            L_w[u, v] -= w
            L_w[v, u] -= w
            
            b_flow[u] += w * r_val
            b_flow[v] -= w * r_val
            
        # Regularized system: (L_w + lambda * I) c = b_flow + lambda * c_prior_local
        c_prior_local = c_prior[idxs]
        A = L_w + reg_lambda * np.eye(K)
        b = b_flow + reg_lambda * c_prior_local
        
        try:
            c_local_sol = np.linalg.solve(A, b)
            c_out[idxs] = c_local_sol
        except np.linalg.LinAlgError:
            c_out[idxs] = c_prior_local
            
    return c_out

def main():
    print("=== Stage 74 - Step 10: Graph Laplacian Anchoring ===")
    os.makedirs("results/stage74", exist_ok=True)
    
    # 1. Load Data
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_pairs_dev = pd.read_parquet("results/stage74/stage74_pairwise_oof.parquet")
    
    y_true_dev = df_dev['y_true'].values
    y_s66_dev = df_dev['y_stage66'].values
    e_dev = y_true_dev - y_s66_dev
    complexes_dev = df_dev['complex_id'].values
    N_dev = len(df_dev)
    
    # Load complex shift as part of prior
    shift_dev = np.load("results/stage74/stage74_complex_shift_dev.npy")
    shift_bench = np.load("results/stage74/stage74_complex_shift_bench.npy")
    
    # Simple mutation-local prior from physical features
    from sklearn.linear_model import HuberRegressor
    from sklearn.preprocessing import StandardScaler
    phys_features = [
        'hb_sidechain_mut', 'delta_charge', 'wt_charge', 'wt_pI', 'sc_donors_wt',
        'delta_pI', 'delta_donors', 'sc_acceptors_wt', 'mut_sasa', 'contacts_CN',
        'contacts_NN', 'contacts_NO', 'contact_bin_3A', 'delta_acceptors',
        'polar_contacts', 'hb_total', 'hb_sidechain_wt', 'contact_density',
        'total_contacts', 'delta_volume', 'delta_hydropathy', 'blosum62_score',
        'delta_vdw_energy', 'delta_elec_energy'
    ]
    scaler_phys = StandardScaler().fit(df_dev[phys_features].values)
    Z_phys_dev = scaler_phys.transform(df_dev[phys_features].values)
    
    df_bench_feat = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    df_s66_bench = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    Z_phys_bench = scaler_phys.transform(df_bench_feat[phys_features].values)
    N_bench = len(df_s66_bench)
    complexes_bench = df_s66_bench['complex_id'].values
    
    # GroupKFold to get local prior on dev
    gkf = GroupKFold(n_splits=5)
    local_prior_dev = np.zeros(N_dev)
    for tr_idx, va_idx in gkf.split(Z_phys_dev, e_dev, groups=complexes_dev):
        reg = HuberRegressor(epsilon=1.35, max_iter=300).fit(Z_phys_dev[tr_idx], e_dev[tr_idx])
        local_prior_dev[va_idx] = reg.predict(Z_phys_dev[va_idx])
        
    reg_full_local = HuberRegressor(epsilon=1.35, max_iter=300).fit(Z_phys_dev, e_dev)
    local_prior_bench = reg_full_local.predict(Z_phys_bench)
    
    # Combined prior = 0.5 * local + 0.5 * complex_shift
    c_prior_dev = 0.5 * np.clip(local_prior_dev, -0.4, 0.4) + 0.5 * shift_dev
    c_prior_bench = 0.5 * np.clip(local_prior_bench, -0.4, 0.4) + 0.5 * shift_bench
    
    # 2. Tune Lambda under complete-complex validation
    lambda_grid = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
    print("\n  Evaluating Graph Laplacian Regularization Parameter lambda:")
    print(f"  {'Lambda':<10} | {'CV MSE':>9} | {'CV MAE':>8} | {'CV Pearson r':>14} | {'Mean |c|':>10}")
    print("  " + "-"*60)
    
    best_lambda = 1.0
    best_mse = float('inf')
    lambda_results = {}
    
    for lam in lambda_grid:
        c_anchored = solve_graph_laplacian_consensus(N_dev, complexes_dev, df_pairs_dev, c_prior_dev, reg_lambda=lam)
        res_anchored = e_dev - c_anchored
        mse_lam = float(np.mean(res_anchored**2))
        mae_lam = float(np.mean(np.abs(res_anchored)))
        r_lam = float(np.corrcoef(e_dev, c_anchored)[0, 1])
        mean_c = float(np.mean(np.abs(c_anchored)))
        
        print(f"  {lam:<10.2f} | {mse_lam:9.4f} | {mae_lam:8.4f} | {r_lam:+14.4f} | {mean_c:10.4f}")
        lambda_results[str(lam)] = {
            "lambda": lam,
            "cv_mse": mse_lam,
            "cv_mae": mae_lam,
            "cv_pearson_r": r_lam,
            "mean_correction_magnitude": mean_c
        }
        if mse_lam < best_mse:
            best_mse = mse_lam
            best_lambda = lam
            
    print(f"\n  Selected Optimal Lambda: {best_lambda:.2f} (MSE={best_mse:.4f})")
    
    # 3. Solve on Benchmark
    df_pairs_bench = pd.read_csv("results/stage74/STAGE74_PAIRWISE_PREDICTIONS.csv")
    c_anchored_dev_final = solve_graph_laplacian_consensus(N_dev, complexes_dev, df_pairs_dev, c_prior_dev, reg_lambda=best_lambda)
    c_anchored_bench_final = solve_graph_laplacian_consensus(N_bench, complexes_bench, df_pairs_bench, c_prior_bench, reg_lambda=best_lambda)
    
    np.save("results/stage74/stage74_c_anchored_dev.npy", c_anchored_dev_final)
    np.save("results/stage74/stage74_c_anchored_bench.npy", c_anchored_bench_final)
    
    metrics = {
        "lambda_grid_evaluations": lambda_results,
        "selected_lambda": best_lambda,
        "cv_best_mse": best_mse,
        "dev_mean_abs_correction": float(np.mean(np.abs(c_anchored_dev_final))),
        "bench_mean_abs_correction": float(np.mean(np.abs(c_anchored_bench_final)))
    }
    with open("results/stage74/stage74_anchoring_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("  Saved stage74_anchoring_metrics.json")

if __name__ == "__main__":
    main()
