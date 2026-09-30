"""
Stage 72 - Script 13: Unsupervised Test-Domain Adaptation (CORAL + Mahalanobis OOD)
Aligns source (dev) and target (benchmark) feature distributions without labels:
  1. Feature-space covariance alignment (CORAL)
  2. Mahalanobis distance from developmental manifold
  3. Domain transferability confidence gate: g_domain in [0, 1]
Outputs:
  results/stage72/STAGE72_DOMAIN_ADAPTATION.csv
  results/stage72/stage72_domain_adaptation_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.linalg import fractional_matrix_power

def compute_coral_transform(X_source, X_target, reg=1e-3):
    """
    Computes CORAL alignment transformation matrix:
      A = C_source^(-1/2) @ C_target^(1/2)
    """
    cov_s = np.cov(X_source, rowvar=False) + reg * np.eye(X_source.shape[1])
    cov_t = np.cov(X_target, rowvar=False) + reg * np.eye(X_target.shape[1])
    
    inv_sqrt_s = fractional_matrix_power(cov_s, -0.5).real
    sqrt_t = fractional_matrix_power(cov_t, 0.5).real
    
    A = inv_sqrt_s @ sqrt_t
    return A, cov_s

def compute_mahalanobis_distances(X, mean_ref, cov_ref, reg=1e-3):
    """
    Computes Mahalanobis distances from reference distribution.
    """
    cov_reg = cov_ref + reg * np.eye(cov_ref.shape[0])
    inv_cov = np.linalg.pinv(cov_reg)
    diff = X - mean_ref
    # (diff @ inv_cov * diff).sum(axis=1)
    dist_sq = np.sum(diff @ inv_cov * diff, axis=1)
    dist = np.sqrt(np.maximum(dist_sq, 0))
    return dist

def main():
    print("=== Stage 72 - Step 13: Unsupervised Test-Domain Adaptation ===")
    os.makedirs("results/stage72", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_bench = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    
    # 24 core physical features present in both
    phys_features = [
        'hb_sidechain_mut', 'delta_charge', 'wt_charge', 'wt_pI', 'sc_donors_wt',
        'delta_pI', 'delta_donors', 'sc_acceptors_wt', 'mut_sasa', 'contacts_CN',
        'contacts_NN', 'contacts_NO', 'contact_bin_3A', 'delta_acceptors',
        'polar_contacts', 'hb_total', 'hb_sidechain_wt', 'contact_density',
        'total_contacts', 'delta_volume', 'delta_hydropathy', 'blosum62_score',
        'delta_vdw_energy', 'delta_elec_energy'
    ]
    
    X_dev = df_dev[phys_features].values
    X_bench = df_bench[phys_features].values
    
    # Standardize based strictly on dev
    mu_dev = np.mean(X_dev, axis=0)
    std_dev = np.std(X_dev, axis=0) + 1e-6
    
    Z_dev = (X_dev - mu_dev) / std_dev
    Z_bench = (X_bench - mu_dev) / std_dev
    
    # 1. Compute CORAL alignment matrix
    A_coral, cov_dev = compute_coral_transform(Z_dev, Z_bench)
    
    # Frobenius distance between covariances before and after
    cov_b = np.cov(Z_bench, rowvar=False)
    dist_before = float(np.linalg.norm(cov_dev - cov_b, 'fro'))
    
    Z_dev_coral = Z_dev @ A_coral
    cov_dev_coral = np.cov(Z_dev_coral, rowvar=False)
    dist_after = float(np.linalg.norm(cov_dev_coral - cov_b, 'fro'))
    
    print(f"  CORAL Covariance Frobenius Distance:")
    print(f"    Before alignment: {dist_before:.4f}")
    print(f"    After alignment:  {dist_after:.4f} (reduction: {(1 - dist_after/dist_before)*100:.1f}%)")
    
    # 2. Compute Mahalanobis OOD distance for benchmark samples
    d_mahal_bench = compute_mahalanobis_distances(Z_bench, np.zeros(len(phys_features)), cov_dev)
    d_mahal_dev = compute_mahalanobis_distances(Z_dev, np.zeros(len(phys_features)), cov_dev)
    
    med_dev_dist = float(np.median(d_mahal_dev))
    print(f"  Mahalanobis Distance Median - Dev: {med_dev_dist:.2f} | Bench: {float(np.median(d_mahal_bench)):.2f}")
    
    # Domain transfer confidence: smooth sigmoidal drop-off for extreme OOD points
    # Points near dev distribution have g_domain ~ 1.0; points > 3x median shrink towards 0
    scale = 1.5 * med_dev_dist
    g_domain_bench = 1.0 / (1.0 + (d_mahal_bench / scale)**2)
    
    pct_confident = float(np.mean(g_domain_bench > 0.7) * 100)
    print(f"  Benchmark samples with high domain confidence (>0.7): {pct_confident:.1f}%")
    
    # Save adaptation map
    df_adapt = pd.DataFrame({
        "bench_idx": np.arange(len(df_bench)),
        "mahalanobis_ood_dist": d_mahal_bench,
        "g_domain": g_domain_bench,
        "is_severe_ood": (d_mahal_bench > 2.5 * med_dev_dist).astype(int)
    })
    
    out_csv = "results/stage72/STAGE72_DOMAIN_ADAPTATION.csv"
    df_adapt.to_csv(out_csv, index=False)
    print(f"  Saved domain adaptation map: {out_csv}")
    
    metrics = {
        "n_features": len(phys_features),
        "frobenius_dist_before": dist_before,
        "frobenius_dist_after": dist_after,
        "alignment_gain_pct": (1.0 - dist_after / dist_before) * 100.0,
        "median_mahalanobis_dev": med_dev_dist,
        "median_mahalanobis_bench": float(np.median(d_mahal_bench)),
        "mean_g_domain_bench": float(np.mean(g_domain_bench)),
        "pct_confident_domain": pct_confident
    }
    with open("results/stage72/stage72_domain_adaptation_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
