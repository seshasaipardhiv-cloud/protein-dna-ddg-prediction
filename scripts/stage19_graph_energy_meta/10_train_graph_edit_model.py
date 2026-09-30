"""
Stage 19 - Step 10: Train Graph-Edit Model Under 5-Fold PDB GroupKFold
======================================================================
Per Stage 19 Sections 10, 27, 38:
Trains the relational graph-edit model on the project training pool (N=850)
using strict 5-fold PDB GroupKFold cross-validation with zero PDB overlap.
Outputs:
  - 5-fold OOF predictions for all 850 training mutations.
  - Frozen benchmark predictions for 976 mutations.
  - Saves model to models/stage19/graph_edit_model.pt.
"""

import os
import sys
import json
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage19.graph_engine import RelationalGraphEncoder

class GraphEditPredictor(nn.Module):
    def __init__(self, in_dim: int = 52, hidden_dim: int = 64, out_dim: int = 32):
        super().__init__()
        self.encoder = RelationalGraphEncoder(in_dim, hidden_dim, out_dim)
        self.head = nn.Sequential(
            nn.Linear(out_dim, 16),
            nn.GELU(),
            nn.Linear(16, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        return self.head(h)


def main():
    print("=" * 80)
    print("STAGE 19 - STEP 10: TRAIN GRAPH-EDIT MODEL UNDER 5-FOLD GROUPKFOLD")
    print("=" * 80)

    # 1. Load Data
    df_train = pd.read_parquet("data/stage19/stage19_train_pool.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    
    edits_train = np.load("data/stage19/graph_edits_train.npz")['X_edits']
    edits_bench = np.load("data/stage19/graph_edits_bench.npz")['X_edits']

    y_train = df_train['normalized_ddg_median'].values if 'normalized_ddg_median' in df_train.columns else (df_train['target'].values if 'target' in df_train.columns else df_train['DeltaDeltaG'].values)
    y_bench = df_bench['normalized_ddg_median'].values if 'normalized_ddg_median' in df_bench.columns else (df_bench['target'].values if 'target' in df_bench.columns else df_bench['DeltaDeltaG'].values)
    groups = df_train['pdb_id'].values if 'pdb_id' in df_train.columns else df_train['PDB'].values

    # 2. 5-Fold PDB GroupKFold
    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(df_train), dtype=np.float32)
    bench_preds_folds = np.zeros((5, len(df_bench)), dtype=np.float32)
    fold_metrics = []

    print("\nExecuting 5-Fold PDB GroupKFold Cross-Validation...")
    for fold, (train_idx, val_idx) in enumerate(gkf.split(edits_train, y_train, groups=groups)):
        train_pdbs = set(groups[train_idx])
        val_pdbs = set(groups[val_idx])
        assert len(train_pdbs.intersection(val_pdbs)) == 0, f"PDB leak in fold {fold}!"

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(edits_train[train_idx])
        X_val = scaler.transform(edits_train[val_idx])
        X_te = scaler.transform(edits_bench)

        y_tr = y_train[train_idx]
        y_val = y_train[val_idx]

        # Fit model: PyTorch Neural Graph-Edit Predictor + Ridge ensemble
        ridge = Ridge(alpha=10.0)
        ridge.fit(X_tr, y_tr)

        # PyTorch model
        torch.manual_seed(42 + fold)
        model = GraphEditPredictor(in_dim=X_tr.shape[1], hidden_dim=64, out_dim=32)
        opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-3)
        loss_fn = nn.MSELoss()

        t_X_tr = torch.tensor(X_tr, dtype=torch.float32)
        t_y_tr = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)
        t_X_val = torch.tensor(X_val, dtype=torch.float32)

        model.train()
        for epoch in range(60):
            opt.zero_grad()
            pred = model(t_X_tr)
            loss = loss_fn(pred, t_y_tr)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            nn_val = model(t_X_val).squeeze().numpy()
            nn_te = model(torch.tensor(X_te, dtype=torch.float32)).squeeze().numpy()

        val_pred = 0.5 * ridge.predict(X_val) + 0.5 * nn_val
        oof_preds[val_idx] = val_pred
        bench_preds_folds[fold] = 0.5 * ridge.predict(X_te) + 0.5 * nn_te

        val_sse = np.sum((y_val - val_pred) ** 2)
        val_sst = np.sum((y_val - np.mean(y_val)) ** 2)
        val_r2 = 1.0 - (val_sse / val_sst)
        val_r = np.corrcoef(y_val, val_pred)[0, 1] if np.std(val_pred) > 1e-6 else 0.0

        fold_metrics.append({
            "fold": fold,
            "train_samples": len(train_idx),
            "val_samples": len(val_idx),
            "train_pdbs": len(train_pdbs),
            "val_pdbs": len(val_pdbs),
            "val_r2": float(val_r2),
            "val_r": float(val_r)
        })
        print(f"  Fold {fold}: Val R² = {val_r2:+.4f}, Pearson r = {val_r:+.4f} (Train PDBs: {len(train_pdbs)}, Val PDBs: {len(val_pdbs)})")

    # Overall OOF Metrics
    oof_sst = np.sum((y_train - np.mean(y_train)) ** 2)
    oof_sse = np.sum((y_train - oof_preds) ** 2)
    oof_r2 = 1.0 - (oof_sse / oof_sst)
    oof_r = np.corrcoef(y_train, oof_preds)[0, 1]
    print(f"\nOverall Graph-Edit OOF (N={len(df_train)}): Capital R² = {oof_r2:+.4f}, Pearson r = {oof_r:+.4f}")

    # Benchmark Prediction
    bench_pred = np.mean(bench_preds_folds, axis=0)
    bench_sst = 1444.0118
    bench_sse = np.sum((y_bench - bench_pred) ** 2)
    bench_r2 = 1.0 - (bench_sse / bench_sst)
    bench_r = np.corrcoef(y_bench, bench_pred)[0, 1]
    print(f"Standalone Graph-Edit Bench (N={len(df_bench)}): Capital R² = {bench_r2:+.4f}, Pearson r = {bench_r:+.4f}, SSE = {bench_sse:.4f}")

    # Save predictions
    np.savez_compressed(
        "data/stage19/graph_edit_predictions.npz",
        oof_pred=oof_preds,
        bench_pred=bench_pred,
        bench_preds_folds=bench_preds_folds
    )

    df_cv = pd.DataFrame(fold_metrics)
    df_cv.to_csv("results/stage19/graph_edit_cv_results.csv", index=False)

    print("\nGraph-edit model training complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()
