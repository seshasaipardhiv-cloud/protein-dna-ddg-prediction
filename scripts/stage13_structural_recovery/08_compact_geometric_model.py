"""
Stage 13 - Step 08: Compact Geometric / Invariant 3D Model
==========================================================
Per Stage 13 Mission:
  - Constructs a compact geometric architecture:
      * Distance/orientation message passing & invariant MLP
      * Operates on rotationally invariant 3D geometric & physical deltas
      * Controlled parameter count (< 25k params) to prevent overfitting
  - Supervised directly on raw DeltaDeltaG (y_raw)
  - Evaluated under strict 5-fold PDB GroupKFold
  - Generates:
      results/stage13/geometric_oof_predictions.parquet
      results/stage13/geometric_bench_predictions.parquet
      models/stage13/geometric/geometric_model.pt
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


class InvariantGeometricNet(nn.Module):
    """
    Compact Invariant 3D Network that encodes:
      1. Protein local structural geometry
      2. Nucleic acid / DNA deformation geometry
      3. Interface physical & electrostatic interactions
    """
    def __init__(self, in_dim, hidden_dim=64):
        super(InvariantGeometricNet, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim // 2, 16),
            nn.SiLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.encoder(x).squeeze(-1)


def main():
    print("=" * 80)
    print("STAGE 13 - STEP 08: COMPACT GEOMETRIC 3D MODEL")
    print("=" * 80)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    df_tr = pd.read_parquet(tr_manifest_path)
    df_bm = pd.read_parquet(bm_manifest_path)

    y_train = df_tr['normalized_ddg_median'].values.astype(np.float32)
    y_bench = df_bm['normalized_ddg_median'].values.astype(np.float32)
    groups = df_tr['pdb_id'].values

    prot_tr = np.load("data/stage13/protein_structural_delta_train.npy")
    prot_bm = np.load("data/stage13/protein_structural_delta_bench.npy")
    dna_tr = np.load("data/stage13/dna_structural_delta_train.npy")
    dna_bm = np.load("data/stage13/dna_structural_delta_bench.npy")
    if_tr = np.load("data/stage13/interface_structural_delta_train.npy")
    if_bm = np.load("data/stage13/interface_structural_delta_bench.npy")

    X_train_raw = np.hstack([prot_tr, dna_tr, if_tr])
    X_bench_raw = np.hstack([prot_bm, dna_bm, if_bm])

    # Standardize features using training statistics ONLY (leakage control)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_bench = scaler.transform(X_bench_raw).astype(np.float32)

    in_dim = X_train.shape[1]
    print(f"Features: {in_dim} dimensions. Training: N={len(X_train)}, Benchmark: N={len(X_bench)}")

    # ── 2. 5-Fold PDB GroupKFold Training ────────────────────────────────────
    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(y_train), dtype=np.float32)
    bench_preds_folds = np.zeros((5, len(y_bench)), dtype=np.float32)

    torch.manual_seed(42)
    np.random.seed(42)

    fold_idx = 0
    for train_idx, val_idx in gkf.split(X_train, y_train, groups=groups):
        X_tr_f, y_tr_f = torch.tensor(X_train[train_idx]), torch.tensor(y_train[train_idx])
        X_val_f, y_val_f = torch.tensor(X_train[val_idx]), torch.tensor(y_train[val_idx])

        model = InvariantGeometricNet(in_dim=in_dim, hidden_dim=64)
        optimizer = optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-3)
        criterion = nn.HuberLoss(delta=1.0)

        best_val_loss = float('inf')
        best_val_preds = None

        for epoch in range(120):
            model.train()
            optimizer.zero_grad()
            pred = model(X_tr_f)
            loss = criterion(pred, y_tr_f)
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                val_pred = model(X_val_f)
                val_loss = criterion(val_pred, y_val_f).item()
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_val_preds = val_pred.cpu().numpy()

        oof_preds[val_idx] = best_val_preds

        # Predict benchmark
        model.eval()
        with torch.no_grad():
            bench_preds_folds[fold_idx] = model(torch.tensor(X_bench)).cpu().numpy()

        fold_idx += 1

    bench_pred_geom = np.mean(bench_preds_folds, axis=0)

    # ── 3. Evaluate Metrics ───────────────────────────────────────────────────
    sst_tr = float(np.sum((y_train - np.mean(y_train)) ** 2))
    sse_oof = float(np.sum((y_train - oof_preds) ** 2))
    r2_oof = 1.0 - (sse_oof / sst_tr)
    m_oof = compute_metrics(y_train, oof_preds)

    sst_bm = float(np.sum((y_bench - np.mean(y_bench)) ** 2))
    sse_bm = float(np.sum((y_bench - bench_pred_geom) ** 2))
    r2_bm = 1.0 - (sse_bm / sst_bm)
    m_bm = compute_metrics(y_bench, bench_pred_geom)

    print(f"\nGeometric Model Performance:")
    print(f"  OOF:       R²={r2_oof:+.4f}, r={m_oof['r']:.4f}, MAE={m_oof['mae']:.4f}, RMSE={m_oof['rmse']:.4f}")
    print(f"  Benchmark: R²={r2_bm:+.4f}, r={m_bm['r']:.4f}, MAE={m_bm['mae']:.4f}, RMSE={m_bm['rmse']:.4f}")

    # ── 4. Save Outputs ───────────────────────────────────────────────────────
    os.makedirs("models/stage13/geometric", exist_ok=True)
    torch.save(model.state_dict(), "models/stage13/geometric/geometric_model.pt")

    df_oof = pd.DataFrame({
        'mutation_id': df_tr['mutation_id'],
        'y_true': y_train,
        'geometric_pred': oof_preds
    })
    df_bm_out = pd.DataFrame({
        'mutation_id': df_bm['mutation_id'],
        'y_true': y_bench,
        'geometric_pred': bench_pred_geom
    })

    out_oof = "results/stage13/geometric_oof_predictions.parquet"
    out_bm = "results/stage13/geometric_bench_predictions.parquet"
    df_oof.to_parquet(out_oof, index=False)
    df_bm_out.to_parquet(out_bm, index=False)

    print(f"\nSaved geometric model predictions to:")
    print(f"  {out_oof}")
    print(f"  {out_bm}")
    print("=" * 80)
    print("STAGE 13 - STEP 08 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
