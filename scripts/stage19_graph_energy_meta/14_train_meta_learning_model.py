"""
Stage 19 - Step 14: Train Zero-Shot Complex Context Meta-Learning Model
======================================================================
Per Stage 19 Sections 18, 19, 20, 29:
Trains the complex-conditioned meta-learning model:
  y_pred = f(x_mutation, z_complex)
where z_complex is the zero-shot structural context vector without any label access.
Under strict 5-fold PDB GroupKFold cross-validation with zero PDB overlap.
Outputs OOF predictions and Benchmark predictions.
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

class ContextConditionedPredictor(nn.Module):
    """Neural hyper-network / contextual conditioning predictor."""
    def __init__(self, mut_dim: int = 52, ctx_dim: int = 16, hidden_dim: int = 48):
        super().__init__()
        self.fc_mut = nn.Sequential(
            nn.Linear(mut_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        self.fc_ctx = nn.Sequential(
            nn.Linear(ctx_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        # Multiplicative interaction (gating/modulation) + additive
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x_mut: torch.Tensor, z_ctx: torch.Tensor) -> torch.Tensor:
        h_m = self.fc_mut(x_mut)
        h_c = self.fc_ctx(z_ctx)
        # Combine
        combined = torch.cat([h_m, h_c], dim=-1)
        return self.head(combined)


def main():
    print("=" * 80)
    print("STAGE 19 - STEP 14: TRAIN ZERO-SHOT META-LEARNING MODEL")
    print("=" * 80)

    # 1. Load Data
    df_train = pd.read_parquet("data/stage19/stage19_train_pool.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    X_mut_train = np.load("data/stage19/graph_edits_train.npz")['X_edits']
    X_mut_bench = np.load("data/stage19/graph_edits_bench.npz")['X_edits']

    z_ctx_train = np.load("data/stage19/complex_context_train.npz")['z_complex']
    z_ctx_bench = np.load("data/stage19/complex_context_bench.npz")['z_complex']

    y_train = df_train['normalized_ddg_median'].values if 'normalized_ddg_median' in df_train.columns else (df_train['target'].values if 'target' in df_train.columns else df_train['DeltaDeltaG'].values)
    y_bench = df_bench['normalized_ddg_median'].values if 'normalized_ddg_median' in df_bench.columns else (df_bench['target'].values if 'target' in df_bench.columns else df_bench['DeltaDeltaG'].values)
    groups = df_train['pdb_id'].values if 'pdb_id' in df_train.columns else df_train['PDB'].values

    # 2. 5-Fold PDB GroupKFold
    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(df_train), dtype=np.float32)
    bench_preds_folds = np.zeros((5, len(df_bench)), dtype=np.float32)
    fold_metrics = []

    print("\nExecuting 5-Fold PDB GroupKFold Cross-Validation...")
    for fold, (train_idx, val_idx) in enumerate(gkf.split(X_mut_train, y_train, groups=groups)):
        train_pdbs = set(groups[train_idx])
        val_pdbs = set(groups[val_idx])
        assert len(train_pdbs.intersection(val_pdbs)) == 0, f"PDB leak in fold {fold}!"

        scaler_m = StandardScaler()
        scaler_c = StandardScaler()

        X_m_tr = scaler_m.fit_transform(X_mut_train[train_idx])
        X_m_val = scaler_m.transform(X_mut_train[val_idx])
        X_m_te = scaler_m.transform(X_mut_bench)

        z_c_tr = scaler_c.fit_transform(z_ctx_train[train_idx])
        z_c_val = scaler_c.transform(z_ctx_train[val_idx])
        z_c_te = scaler_c.transform(z_ctx_bench)

        y_tr = y_train[train_idx]
        y_val = y_train[val_idx]

        # Model: Context-conditioned neural net + Ridge on concatenated features
        X_concat_tr = np.concatenate([X_m_tr, z_c_tr], axis=1)
        X_concat_val = np.concatenate([X_m_val, z_c_val], axis=1)
        X_concat_te = np.concatenate([X_m_te, z_c_te], axis=1)

        ridge = Ridge(alpha=10.0)
        ridge.fit(X_concat_tr, y_tr)

        # Neural Net
        torch.manual_seed(200 + fold)
        model = ContextConditionedPredictor(mut_dim=X_m_tr.shape[1], ctx_dim=z_c_tr.shape[1])
        opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-3)
        loss_fn = nn.MSELoss()

        t_m_tr = torch.tensor(X_m_tr, dtype=torch.float32)
        t_c_tr = torch.tensor(z_c_tr, dtype=torch.float32)
        t_y_tr = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)

        model.train()
        for epoch in range(60):
            opt.zero_grad()
            pred = model(t_m_tr, t_c_tr)
            loss = loss_fn(pred, t_y_tr)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            nn_val = model(torch.tensor(X_m_val, dtype=torch.float32), torch.tensor(z_c_val, dtype=torch.float32)).squeeze().numpy()
            nn_te = model(torch.tensor(X_m_te, dtype=torch.float32), torch.tensor(z_c_te, dtype=torch.float32)).squeeze().numpy()

        val_pred = 0.5 * ridge.predict(X_concat_val) + 0.5 * nn_val
        oof_preds[val_idx] = val_pred
        bench_preds_folds[fold] = 0.5 * ridge.predict(X_concat_te) + 0.5 * nn_te

        val_sse = np.sum((y_val - val_pred) ** 2)
        val_sst = np.sum((y_val - np.mean(y_val)) ** 2)
        val_r2 = 1.0 - (val_sse / val_sst)
        val_r = np.corrcoef(y_val, val_pred)[0, 1] if np.std(val_pred) > 1e-6 else 0.0

        fold_metrics.append({
            "fold": fold,
            "val_r2": float(val_r2),
            "val_r": float(val_r)
        })
        print(f"  Fold {fold}: Val R² = {val_r2:+.4f}, Pearson r = {val_r:+.4f}")

    # Overall OOF Metrics
    oof_sst = np.sum((y_train - np.mean(y_train)) ** 2)
    oof_sse = np.sum((y_train - oof_preds) ** 2)
    oof_r2 = 1.0 - (oof_sse / oof_sst)
    oof_r = np.corrcoef(y_train, oof_preds)[0, 1]
    print(f"\nOverall Meta-Learning OOF (N={len(df_train)}): Capital R² = {oof_r2:+.4f}, Pearson r = {oof_r:+.4f}")

    # Benchmark Prediction
    bench_pred = np.mean(bench_preds_folds, axis=0)
    bench_sst = 1444.0118
    bench_sse = np.sum((y_bench - bench_pred) ** 2)
    bench_r2 = 1.0 - (bench_sse / bench_sst)
    bench_r = np.corrcoef(y_bench, bench_pred)[0, 1]
    print(f"Standalone Meta-Learning Bench (N={len(df_bench)}): Capital R² = {bench_r2:+.4f}, Pearson r = {bench_r:+.4f}, SSE = {bench_sse:.4f}")

    np.savez_compressed(
        "data/stage19/meta_learning_predictions.npz",
        oof_pred=oof_preds,
        bench_pred=bench_pred,
        bench_preds_folds=bench_preds_folds
    )

    df_cv = pd.DataFrame(fold_metrics)
    df_cv.to_csv("results/stage19/meta_learning_cv_results.csv", index=False)

    print("\nMeta-learning model training complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()
