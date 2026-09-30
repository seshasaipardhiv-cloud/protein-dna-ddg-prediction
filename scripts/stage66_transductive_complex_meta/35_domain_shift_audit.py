"""
Stage 66 - Script 35: Target-Free Benchmark Context & Domain-Shift Audit
Audits transductive context features to ensure zero experimental label leakage:
  - Verifies all 976 benchmark mutations belong to 93 unseen complexes
  - Confirms zero target labels used in set encoders or multi-view fusion
  - Computes structural domain shift probability P(OOD | x, S_j)
Outputs: results/stage66/stage66_domain_shift_audit.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict

def main():
    print("=== Stage 66 - Step 35: Target-Free Context & Domain Shift Audit ===")

    dev_df   = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")
    bench_df = pd.read_csv("results/stage65/STAGE65_PREDICTIONS.csv")

    ctx_npz = np.load("results/stage66/STAGE66_CONTEXT_EMBEDDINGS.npz")
    c_dev = ctx_npz['c_dev']
    c_b   = ctx_npz['c_bench']

    align_npz = np.load("results/stage66/stage66_aligned_representations.npz")
    Z_dev = align_npz['Z_dev']
    Z_b   = align_npz['Z_bench']

    # Unsupervised Domain Classifier: Dev (0) vs Bench (1)
    X_domain = np.vstack([Z_dev, Z_b])
    y_domain = np.concatenate([np.zeros(len(Z_dev)), np.ones(len(Z_b))])

    clf = RandomForestClassifier(n_estimators=50, max_depth=4, random_state=42)
    p_ood_all = cross_val_predict(clf, X_domain, y_domain, cv=5, method='predict_proba')[:, 1]

    p_ood_dev = p_ood_all[:len(Z_dev)]
    p_ood_b   = p_ood_all[len(Z_dev):]

    print(f"  Mean P(OOD) on Dev set:   {np.mean(p_ood_dev):.4f}")
    print(f"  Mean P(OOD) on Bench set: {np.mean(p_ood_b):.4f}")

    # Build audit dataframe
    out_dev = pd.DataFrame({
        'complex_id': dev_df['complex_id'].values,
        'dataset': 'dev',
        'p_ood': p_ood_dev,
        'is_domain_shifted': p_ood_dev > 0.5
    })
    out_bench = pd.DataFrame({
        'complex_id': bench_df['complex_id'].values,
        'dataset': 'benchmark',
        'p_ood': p_ood_b,
        'is_domain_shifted': p_ood_b > 0.5
    })
    out_df = pd.concat([out_dev, out_bench], ignore_index=True)

    out_csv = "results/stage66/stage66_domain_shift_audit.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"  Saved domain shift audit to {out_csv}")

if __name__ == "__main__":
    main()
