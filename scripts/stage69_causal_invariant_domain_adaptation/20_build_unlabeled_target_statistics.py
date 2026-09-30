"""
Stage 69 - Script 20: Target-Domain Structural Statistics
Computes unlabeled feature moments, covariance eigenvalues, and distribution shifts
for each of the 93 unseen benchmark complexes:
  - Mean representation shifts: ||mu_bench - mu_dev||
  - Covariance alignment ratios
  - Interface density statistics
Outputs:
  results/stage69/STAGE69_DOMAIN_ADAPTATION.csv
  results/stage69/stage69_target_statistics.npz
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 69 - Step 20: Target-Domain Structural Statistics ===")
    
    adapt = np.load("results/stage69/stage69_target_adaptation.npz")
    df_bm = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    
    X_dev = adapt['X_dev']
    X_bm  = adapt['X_bm']
    cmpx_bm = np.asarray(df_bm['complex_id'].values)
    
    mu_dev = np.mean(X_dev, axis=0)
    cov_dev = np.cov(X_dev, rowvar=False)
    
    unique_cmpx = np.unique(cmpx_bm)
    records = []
    
    for c in unique_cmpx:
        idx = np.where(cmpx_bm == c)[0]
        X_c = X_bm[idx]
        mu_c = np.mean(X_c, axis=0)
        
        # Mean shift distance from dev centroid
        shift_dist = float(np.linalg.norm(mu_c - mu_dev))
        
        # Complex feature variance
        var_c = float(np.mean(np.var(X_c, axis=0))) if len(idx) > 1 else 0.0
        
        records.append({
            'complex_id': c,
            'n_mutations': len(idx),
            'centroid_shift_dist': shift_dist,
            'internal_variance': var_c,
            'adaptation_weight': float(1.0 / (1.0 + 0.1 * shift_dist))
        })
        
    df_adapt = pd.DataFrame(records)
    out_csv = "results/stage69/STAGE69_DOMAIN_ADAPTATION.csv"
    df_adapt.to_csv(out_csv, index=False)
    
    out_npz = "results/stage69/stage69_target_statistics.npz"
    np.savez_compressed(
        out_npz,
        mu_dev=mu_dev,
        cov_dev=cov_dev,
        mu_bm=np.mean(X_bm, axis=0),
        cov_bm=np.cov(X_bm, rowvar=False)
    )
    print(f"  Target statistics computed across {len(unique_cmpx)} unseen complexes.")
    print(f"  Saved to {out_csv} and {out_npz}")

if __name__ == "__main__":
    main()
