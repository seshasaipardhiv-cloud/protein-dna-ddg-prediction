"""
Stage 67 - Script 27: Train Expert 7 - Network Propagation Model
Network diffusion model capturing 1-hop to 5-hop allosteric perturbation spread.
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

def main():
    print("=== Stage 67 - Step 27: Training Expert 7 (Network Propagation Model) ===")

    net = np.load("results/stage67/stage67_network_propagation.npz")
    X_dev = net['z_prop_dev']
    X_bm  = net['z_prop_bm']

    dev_df = pd.read_parquet("results/stage67/stage67_aligned_dev.parquet")
    y_dev = dev_df['y_true'].values
    groups = dev_df['complex_id'].values

    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros_like(y_dev)

    for train_idx, val_idx in gkf.split(X_dev, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-2, 3, 20))
        reg.fit(X_dev[train_idx], y_dev[train_idx])
        oof_preds[val_idx] = reg.predict(X_dev[val_idx])

    final_reg = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_dev, y_dev)
    bench_preds = final_reg.predict(X_bm)

    sse_oof = float(np.sum((y_dev - oof_preds)**2))
    print(f"  Expert 7 OOF SSE: {sse_oof:.4f}")

    out_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'],
        'complex_id': dev_df['complex_id'],
        'y_true': y_dev,
        'pred_expert7_network': oof_preds
    })
    out_df.to_csv("results/stage67/stage67_expert7_network_oof.csv", index=False)

    np.savez_compressed("results/stage67/stage67_expert7_preds.npz", oof=oof_preds, bench=bench_preds)
    print("  Saved Expert 7 predictions.")

if __name__ == "__main__":
    main()
