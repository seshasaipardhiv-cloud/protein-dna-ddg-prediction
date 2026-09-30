"""
Stage 65 - Script 33: Unsupervised Domain-Shift Audit
Trains an unsupervised domain classifier to detect structural domain shift:
  d(x) = P(OOD | x)
Distinguishes in-distribution development mutations from out-of-distribution environments.

Outputs: results/stage65/stage65_domain_shift_audit.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict

def main():
    print("=== Stage 65 - Step 33: Unsupervised Domain Shift Audit ===")

    env_npz   = np.load("results/stage65/stage65_environment_encoder.npz")
    delta_npz = np.load("results/stage65/stage65_interface_transformations.npz")

    E_dev   = env_npz['e_dev']
    E_bench = env_npz['e_bench']

    dE_dev   = delta_npz['Delta_E_tr']
    dE_bench = delta_npz['Delta_E_b']

    X_dev   = np.hstack([E_dev, dE_dev])
    X_bench = np.hstack([E_bench, dE_bench])

    # Domain discriminator: dev (0) vs bench (1)
    X_domain = np.vstack([X_dev, X_bench])
    y_domain = np.concatenate([np.zeros(len(X_dev)), np.ones(len(X_bench))])

    # Domain discriminator on X_domain (dev=0, bench=1)
    clf = RandomForestClassifier(n_estimators=50, max_depth=4, random_state=42)
    p_ood_all = cross_val_predict(clf, X_domain, y_domain, cv=5, method='predict_proba')[:, 1]

    p_ood_dev = p_ood_all[:len(X_dev)]
    p_ood_bench = p_ood_all[len(X_dev):]

    print(f"  Mean P(OOD) on Dev set:   {np.mean(p_ood_dev):.4f}")
    print(f"  Mean P(OOD) on Bench set: {np.mean(p_ood_bench):.4f}")

    dev_df = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")
    bench_df = pd.read_csv("results/stage64/STAGE64_PREDICTIONS.csv")

    out_dev = pd.DataFrame({
        'complex_id': dev_df['complex_id'].values,
        'dataset': 'dev',
        'p_ood': p_ood_dev,
        'is_domain_shifted': p_ood_dev > 0.5
    })
    out_bench = pd.DataFrame({
        'complex_id': bench_df['complex_id'].values,
        'dataset': 'benchmark',
        'p_ood': p_ood_bench,
        'is_domain_shifted': p_ood_bench > 0.5
    })
    out_df = pd.concat([out_dev, out_bench], ignore_index=True)

    out_path = "results/stage65/stage65_domain_shift_audit.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved domain shift audit to {out_path}")

if __name__ == "__main__":
    main()
