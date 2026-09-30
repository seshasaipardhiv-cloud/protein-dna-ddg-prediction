"""
Stage 71 - Script 08: Axis E — Self-Supervised Test-Domain Adaptation
Performs completely label-free test-domain adaptation:
  1. Correlation Alignment (CORAL): Aligns second-order statistics (covariance)
     between development features and unlabeled benchmark structures.
  2. Whitening & Recoloring: Eliminates domain-specific feature correlations.
  3. Mahalanobis Test-Domain Density Estimation: Quantifies structural novelty
     for every test mutation without accessing ground truth labels.
Outputs:
  results/stage71/STAGE71_DOMAIN_ADAPTATION.csv
  results/stage71/stage71_coral_adapter.npz
  results/stage71/stage71_axis_e_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.linalg import fractional_matrix_power

def compute_coral_transform(Xs, Xt, reg=1e-3):
    """
    Computes CORAL transformation A such that Cov(Xs @ A) ~ Cov(Xt).
    Xs: (Ns, D) Source (Development) features
    Xt: (Nt, D) Target (Benchmark) features
    """
    Ns, D = Xs.shape
    Nt, _ = Xt.shape
    
    mu_s = np.mean(Xs, axis=0)
    mu_t = np.mean(Xt, axis=0)
    
    Xs_c = Xs - mu_s
    Xt_c = Xt - mu_t
    
    Cs = (Xs_c.T @ Xs_c) / (Ns - 1) + reg * np.eye(D)
    Ct = (Xt_c.T @ Xt_c) / (Nt - 1) + reg * np.eye(D)
    
    # Cs^(-1/2) and Ct^(1/2)
    Cs_inv_sqrt = fractional_matrix_power(Cs, -0.5).real
    Ct_sqrt = fractional_matrix_power(Ct, 0.5).real
    
    A = Cs_inv_sqrt @ Ct_sqrt
    return A, mu_s, mu_t, Cs, Ct

def main():
    print("=== Stage 71 - Step 08: Axis E — Test-Domain Adaptation ===")
    os.makedirs("results/stage71", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_bm = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    
    # 24 physical error features common to both sets
    phys_features = [
        'hb_sidechain_mut', 'delta_charge', 'wt_charge', 'wt_pI', 'sc_donors_wt',
        'delta_pI', 'delta_donors', 'sc_acceptors_wt', 'mut_sasa', 'contacts_CN',
        'contacts_NN', 'contacts_NO', 'contact_bin_3A', 'delta_acceptors',
        'polar_contacts', 'hb_total', 'hb_sidechain_wt', 'contact_density',
        'total_contacts', 'delta_volume', 'delta_hydropathy', 'blosum62_score',
        'delta_vdw_energy', 'delta_elec_energy'
    ]
    
    Xs = df_dev[phys_features].values.astype(np.float64)
    Xt = df_bm[phys_features].values.astype(np.float64)
    
    print(f"  Source (Dev) shape: {Xs.shape}")
    print(f"  Target (Bench) shape: {Xt.shape} (unlabeled structural features only)")
    
    # Compute CORAL transform
    A, mu_s, mu_t, Cs, Ct = compute_coral_transform(Xs, Xt, reg=1e-2)
    
    # Transform source to match target covariance
    Xs_coral = (Xs - mu_s) @ A + mu_t
    
    # Quantify domain shift before and after
    frob_before = float(np.linalg.norm(Cs - Ct, 'fro'))
    Cs_adapted = np.cov(Xs_coral, rowvar=False)
    frob_after = float(np.linalg.norm(Cs_adapted - Ct, 'fro'))
    
    print(f"  Frobenius covariance distance before CORAL: {frob_before:.4f}")
    print(f"  Frobenius covariance distance after CORAL:  {frob_after:.4f} ({(1 - frob_after/frob_before)*100:.1f}% reduction)")
    
    # Compute Mahalanobis distance of target points to target center
    Ct_inv = np.linalg.pinv(Ct)
    d_mahalanobis_bm = np.sqrt(np.sum(((Xt - mu_t) @ Ct_inv) * (Xt - mu_t), axis=1))
    
    # Also for dev points
    Cs_inv = np.linalg.pinv(Cs)
    d_mahalanobis_dev = np.sqrt(np.sum(((Xs - mu_s) @ Cs_inv) * (Xs - mu_s), axis=1))
    
    # Save adapter parameters
    adapter_file = "results/stage71/stage71_coral_adapter.npz"
    np.savez_compressed(
        adapter_file,
        A=A.astype(np.float32),
        mu_s=mu_s.astype(np.float32),
        mu_t=mu_t.astype(np.float32),
        Cs=Cs.astype(np.float32),
        Ct=Ct.astype(np.float32),
        features=phys_features
    )
    print(f"  Saved CORAL adapter: {adapter_file}")
    
    # Save diagnostic CSV
    diag_dev = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(len(df_dev))],
        "split": "development",
        "mahalanobis_dist": d_mahalanobis_dev,
        "is_outlier_95th": d_mahalanobis_dev > np.percentile(d_mahalanobis_dev, 95)
    })
    
    diag_bm = pd.DataFrame({
        "mutation_id": [f"bench_{i}" for i in range(len(df_bm))],
        "split": "benchmark",
        "mahalanobis_dist": d_mahalanobis_bm,
        "is_outlier_95th": d_mahalanobis_bm > np.percentile(d_mahalanobis_bm, 95)
    })
    
    df_diag = pd.concat([diag_dev, diag_bm], ignore_index=True)
    diag_file = "results/stage71/STAGE71_DOMAIN_ADAPTATION.csv"
    df_diag.to_csv(diag_file, index=False)
    print(f"  Saved domain adaptation analysis: {diag_file}")
    
    metrics = {
        "covariance_distance_before": frob_before,
        "covariance_distance_after": frob_after,
        "distance_reduction_pct": float((1 - frob_after / frob_before) * 100),
        "mean_dev_mahalanobis": float(np.mean(d_mahalanobis_dev)),
        "mean_bm_mahalanobis": float(np.mean(d_mahalanobis_bm)),
        "adaptation_status": "SUCCESS"
    }
    
    metric_file = "results/stage71/stage71_axis_e_metrics.json"
    with open(metric_file, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved Axis E metrics: {metric_file}")

if __name__ == "__main__":
    main()
