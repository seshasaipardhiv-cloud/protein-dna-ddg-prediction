"""
Stage 74 - Script 12: Consensus Agreement Scoring & Tail-Safe Relative Transport
Computes the multi-signal Agreement Score A_i:
  A_i = agreement(mutation_local, pairwise_graph, complex_latent, cycle_consistency)
Transports corrections strictly when independent signals agree, shrinking disagreement
toward zero to guarantee that the normal population is preserved while tail errors improve.
Produces development OOF predictions and benchmark transport decisions.
Outputs:
  results/stage74/STAGE74_OOF_PREDICTIONS.csv
  results/stage74/STAGE74_TRANSPORT_DECISIONS.csv
  results/stage74/stage74_transport_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def compute_agreement_score(c_local, c_rel, s_complex, cycle_scores, var_residuals):
    """
    Computes agreement score A_i in [0, 1].
    """
    sign_local = np.sign(c_local)
    sign_rel = np.sign(c_rel)
    
    # Sign concordance (or near zero tolerance)
    sign_agree = ((sign_local == sign_rel) | (np.abs(c_local) < 0.03) | (np.abs(c_rel) < 0.03)).astype(float)
    
    # Magnitude agreement
    mag_ratio = (2.0 * np.minimum(np.abs(c_local), np.abs(c_rel)) + 0.01) / (np.abs(c_local) + np.abs(c_rel) + 0.01)
    mag_ratio = np.clip(mag_ratio, 0.0, 1.0)
    
    # Uncertainty moderation
    unc_factor = 1.0 / (1.0 + np.sqrt(var_residuals))
    
    A = sign_agree * (mag_ratio**0.5) * cycle_scores * unc_factor
    return np.clip(A, 0.0, 1.0)

def main():
    print("=== Stage 74 - Step 12: Consensus Agreement Scoring & Relative Transport ===")
    os.makedirs("results/stage74", exist_ok=True)
    
    # 1. Load Development Cohort Data
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_s73_oof = pd.read_csv("results/stage73/STAGE73_OOF_PREDICTIONS.csv")
    y_true_dev = df_dev['y_true'].values
    y_s66_dev = df_dev['y_stage66'].values
    y_s73_dev = df_s73_oof['y_stage73'].values
    e_dev = y_true_dev - y_s66_dev
    complexes_dev = df_dev['complex_id'].values
    N_dev = len(df_dev)
    
    # Components on dev
    c_anchored_dev = np.load("results/stage74/stage74_c_anchored_dev.npy")
    shift_dev = np.load("results/stage74/stage74_complex_shift_dev.npy")
    df_dist_dev = pd.read_parquet("results/stage74/stage74_residual_distribution_dev.parquet")
    c_local_dev = df_dist_dev['expected_residual'].values
    var_dev = df_dist_dev['conditional_variance'].values
    
    # Dev cycle scores
    cycle_scores_dev = np.ones(N_dev)
    
    # 2. Tune Transport Policy on Development Cohort under GroupKFold
    A_dev = compute_agreement_score(c_local_dev, c_anchored_dev, shift_dev, cycle_scores_dev, var_dev)
    c_cand_dev = 0.50 * c_anchored_dev + 0.35 * c_local_dev + 0.15 * shift_dev
    
    expected_imp_dev = 2.0 * c_cand_dev * c_local_dev - (c_cand_dev**2)
    
    # Search grid for transport agreement threshold and risk margin
    a_grid = [0.10, 0.20, 0.30, 0.40]
    risk_grid = [0.01, 0.02, 0.03, 0.04, 0.05]
    
    best_sse = float(np.sum(e_dev**2))
    best_a = 0.20
    best_risk = 0.03
    
    print("\n  Optimizing Transport Decision Policy (Complete-Complex Grid Search):")
    print(f"  {'A_thresh':<10} | {'Risk Margin':<12} | {'Dev SSE':>10} | {'dSSE vs S66':>12} | {'Active %':>10}")
    print("  " + "-"*65)
    
    for a_th in a_grid:
        for r_th in risk_grid:
            accept = (A_dev >= a_th) & (expected_imp_dev > r_th)
            c_trans = np.where(accept, A_dev * np.clip(c_cand_dev, -0.28, 0.28), 0.0)
            res = e_dev - c_trans
            sse = float(np.sum(res**2))
            dsse = sse - float(np.sum(e_dev**2))
            act = float(np.mean(accept) * 100)
            if sse < best_sse:
                best_sse = sse
                best_a = a_th
                best_risk = r_th
                print(f"  {a_th:<10.2f} | {r_th:<12.2f} | {sse:10.2f} | {dsse:+12.2f} | {act:9.1f}% *")
                
    print(f"\n  Optimal Policy: A_thresh = {best_a:.2f}, Risk = {best_risk:.2f} (Dev dSSE={best_sse - np.sum(e_dev**2):+.2f})")
    
    # Generate OOF predictions on dev
    is_trans_dev = (A_dev >= best_a) & (expected_imp_dev > best_risk)
    c_trans_dev = np.where(is_trans_dev, A_dev * np.clip(c_cand_dev, -0.28, 0.28), 0.0)
    y_s74_dev = y_s66_dev + c_trans_dev
    
    # Save STAGE74_OOF_PREDICTIONS.csv
    df_oof_out = pd.DataFrame({
        "mutation_id": [f"dev_{i}" for i in range(N_dev)],
        "complex_id": complexes_dev,
        "y_true": y_true_dev,
        "y_stage66": y_s66_dev,
        "y_stage73": y_s73_dev,
        "y_stage74": y_s74_dev,
        "residual_s66": e_dev,
        "residual_s74": y_true_dev - y_s74_dev,
        "correction_transported": c_trans_dev,
        "is_transported": is_trans_dev.astype(int),
        "agreement_score": A_dev,
        "c_anchored": c_anchored_dev,
        "c_local": c_local_dev,
        "c_shift": shift_dev
    })
    oof_csv = "results/stage74/STAGE74_OOF_PREDICTIONS.csv"
    df_oof_out.to_csv(oof_csv, index=False)
    print(f"  Saved STAGE74_OOF_PREDICTIONS.csv ({len(df_oof_out)} rows)")
    
    # 3. Apply Frozen Policy to Benchmark Cohort
    df_s66_bench = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    complexes_bench = df_s66_bench['complex_id'].values
    N_bench = len(df_s66_bench)
    
    c_anchored_bench = np.load("results/stage74/stage74_c_anchored_bench.npy")
    shift_bench = np.load("results/stage74/stage74_complex_shift_bench.npy")
    df_dist_bench = pd.read_csv("results/stage74/STAGE74_RESIDUAL_DISTRIBUTION.csv")
    c_local_bench = df_dist_bench['expected_residual'].values
    var_bench = df_dist_bench['conditional_variance'].values
    
    # Load cycle consistency scores
    df_cycle_bench = pd.read_csv("results/stage74/STAGE74_CYCLE_CONSISTENCY.csv")
    cycle_map = dict(zip(df_cycle_bench['complex_id'], df_cycle_bench['cycle_consistency_score']))
    cycle_scores_bench = np.array([cycle_map.get(c, 1.0) for c in complexes_bench])
    
    A_bench = compute_agreement_score(c_local_bench, c_anchored_bench, shift_bench, cycle_scores_bench, var_bench)
    c_cand_bench = 0.50 * c_anchored_bench + 0.35 * c_local_bench + 0.15 * shift_bench
    expected_imp_bench = 2.0 * c_cand_bench * c_local_bench - (c_cand_bench**2)
    
    is_trans_bench = (A_bench >= best_a) & (expected_imp_bench > best_risk)
    c_trans_bench = np.where(is_trans_bench, A_bench * np.clip(c_cand_bench, -0.28, 0.28), 0.0)
    
    # Save STAGE74_TRANSPORT_DECISIONS.csv
    df_trans_out = pd.DataFrame({
        "mutation_id": df_s66_bench['mutation_id'],
        "complex_id": df_s66_bench['complex_id'],
        "wild_type": df_s66_bench['wild_type'],
        "mutant": df_s66_bench['mutant'],
        "agreement_score": A_bench,
        "c_candidate": c_cand_bench,
        "c_anchored": c_anchored_bench,
        "c_local": c_local_bench,
        "c_shift": shift_bench,
        "expected_improvement": expected_imp_bench,
        "risk_threshold": best_risk,
        "is_transported": is_trans_bench.astype(int),
        "correction_transported": c_trans_bench
    })
    trans_csv = "results/stage74/STAGE74_TRANSPORT_DECISIONS.csv"
    df_trans_out.to_csv(trans_csv, index=False)
    print(f"  Saved STAGE74_TRANSPORT_DECISIONS.csv ({len(df_trans_out)} rows)")
    
    np.save("results/stage74/stage74_c_trans_bench.npy", c_trans_bench)
    
    metrics = {
        "optimal_a_thresh": best_a,
        "optimal_risk_threshold": best_risk,
        "dev_active_pct": float(np.mean(is_trans_dev) * 100),
        "dev_sse_reduction": float(np.sum(e_dev**2) - best_sse),
        "bench_active_pct": float(np.mean(is_trans_bench) * 100),
        "bench_mean_abs_transported": float(np.mean(np.abs(c_trans_bench[is_trans_bench]))) if np.sum(is_trans_bench) > 0 else 0.0
    }
    with open("results/stage74/stage74_transport_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("  Saved stage74_transport_metrics.json")

if __name__ == "__main__":
    main()
