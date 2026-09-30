"""
Stage 65 - Script 14: Train Graph Transformation Model (Expert 2)
Trains a relational graph model exploiting diffusion across the mutation-family manifold:
  H_diffused = S @ node_features
Enables cross-family transfer for rare/held-out mutation operators.

Outputs: results/stage65/stage65_expert2_graph_oof.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 65 - Step 14: Train Graph Transform Model (Expert 2) ===")

    dev_df    = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")
    graph_npz = np.load("results/stage65/stage65_mutation_family_graph.npz")
    env_npz   = np.load("results/stage65/stage65_environment_encoder.npz")

    y_true = dev_df['y_true'].values
    folds  = dev_df['fold'].values

    X_graph = graph_npz['dev_graph_feats'] # (1180, d_g)
    e_i     = env_npz['e_dev']             # (1180, 16)
    X_full  = np.hstack([X_graph, e_i])

    print(f"  Graph transform feature dimension: {X_full.shape[1]}")

    oof_preds = np.zeros(len(y_true), dtype=np.float32)
    unique_folds = sorted(np.unique(folds))

    for f in unique_folds:
        tr = (folds != f)
        va = (folds == f)

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_full[tr])
        X_va = scaler.transform(X_full[va])

        ridge = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_tr, y_true[tr])
        oof_preds[va] = ridge.predict(X_va)

    sse = float(np.sum((y_true - oof_preds)**2))
    r_corr = float(np.corrcoef(y_true, oof_preds)[0, 1])

    print(f"  Expert 2 (Graph Transform) OOF SSE: {sse:.4f}, Pearson r: {r_corr:.4f}")

    out_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'].values,
        'complex_id': dev_df['complex_id'].values,
        'fold': folds,
        'y_true': y_true,
        'y_pred_exp2': oof_preds,
        'e_exp2': y_true - oof_preds
    })

    out_path = "results/stage65/stage65_expert2_graph_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved Expert 2 OOF predictions to {out_path}")

if __name__ == "__main__":
    main()
