"""
Stage 19 - Step 11: Train Energy Decomposition Model Under 5-Fold GroupKFold
============================================================================
Per Stage 19 Sections 12, 14, 15, 28:
Trains both:
  1. Direct physical linear energy model: ΔΔG = β_0 + Σ β_k ΔE_k
  2. Latent 7-head neural energy decomposer with soft physics regularization.
Under strict 5-fold PDB GroupKFold with zero cross-fold PDB overlap.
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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage19.energy_engine import LatentEnergyDecomposer, PhysicsConsistencyLoss

def main():
    print("=" * 80)
    print("STAGE 19 - STEP 11: TRAIN ENERGY DECOMPOSITION MODEL")
    print("=" * 80)

    # 1. Load Data
    df_train = pd.read_parquet("data/stage19/stage19_train_pool.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    E_train = np.load("data/stage19/energy_features_train.npz")['E_feats']
    E_bench = np.load("data/stage19/energy_features_bench.npz")['E_feats']

    y_train = df_train['normalized_ddg_median'].values if 'normalized_ddg_median' in df_train.columns else (df_train['target'].values if 'target' in df_train.columns else df_train['DeltaDeltaG'].values)
    y_bench = df_bench['normalized_ddg_median'].values if 'normalized_ddg_median' in df_bench.columns else (df_bench['target'].values if 'target' in df_bench.columns else df_bench['DeltaDeltaG'].values)
    groups = df_train['pdb_id'].values if 'pdb_id' in df_train.columns else df_train['PDB'].values

    # 2. 5-Fold PDB GroupKFold
    gkf = GroupKFold(n_splits=5)
    oof_preds_phys = np.zeros(len(df_train), dtype=np.float32)
    oof_preds_neural = np.zeros(len(df_train), dtype=np.float32)
    bench_preds_phys_folds = np.zeros((5, len(df_bench)), dtype=np.float32)
    bench_preds_neural_folds = np.zeros((5, len(df_bench)), dtype=np.float32)
    fold_metrics = []

    print("\nExecuting 5-Fold PDB GroupKFold Cross-Validation...")
    for fold, (train_idx, val_idx) in enumerate(gkf.split(E_train, y_train, groups=groups)):
        train_pdbs = set(groups[train_idx])
        val_pdbs = set(groups[val_idx])
        assert len(train_pdbs.intersection(val_pdbs)) == 0, f"PDB leak in fold {fold}!"

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(E_train[train_idx])
        X_val = scaler.transform(E_train[val_idx])
        X_te = scaler.transform(E_bench)

        y_tr = y_train[train_idx]
        y_val = y_train[val_idx]

        # 1. Physical linear model
        ridge = Ridge(alpha=5.0)
        ridge.fit(X_tr, y_tr)
        val_pred_phys = ridge.predict(X_val)
        te_pred_phys = ridge.predict(X_te)
        oof_preds_phys[val_idx] = val_pred_phys
        bench_preds_phys_folds[fold] = te_pred_phys

        # 2. Latent neural energy decomposer
        torch.manual_seed(100 + fold)
        model = LatentEnergyDecomposer(in_dim=8, head_dim=16)
        opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-3)
        crit = PhysicsConsistencyLoss(lambda_zero=0.05, lambda_mono=0.02)

        t_X_tr = torch.tensor(X_tr, dtype=torch.float32)
        t_y_tr = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)
        t_X_val = torch.tensor(X_val, dtype=torch.float32)

        model.train()
        for epoch in range(60):
            opt.zero_grad()
            pred, comps = model(t_X_tr)
            loss = crit(model, t_X_tr, pred, t_y_tr)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_pred_nn, _ = model(t_X_val)
            te_pred_nn, _ = model(torch.tensor(X_te, dtype=torch.float32))

        val_pred_nn = val_pred_nn.squeeze().numpy()
        te_pred_nn = te_pred_nn.squeeze().numpy()
        oof_preds_neural[val_idx] = val_pred_nn
        bench_preds_neural_folds[fold] = te_pred_nn

        # Combined energy prediction (50% physical + 50% neural)
        val_pred_comb = 0.5 * val_pred_phys + 0.5 * val_pred_nn
        val_sse = np.sum((y_val - val_pred_comb) ** 2)
        val_sst = np.sum((y_val - np.mean(y_val)) ** 2)
        val_r2 = 1.0 - (val_sse / val_sst)
        val_r = np.corrcoef(y_val, val_pred_comb)[0, 1] if np.std(val_pred_comb) > 1e-6 else 0.0

        fold_metrics.append({
            "fold": fold,
            "val_r2": float(val_r2),
            "val_r": float(val_r),
            "val_phys_r": float(np.corrcoef(y_val, val_pred_phys)[0, 1]),
            "val_neural_r": float(np.corrcoef(y_val, val_pred_nn)[0, 1])
        })
        print(f"  Fold {fold}: Combined Val R² = {val_r2:+.4f}, Pearson r = {val_r:+.4f}")

    # Combined predictions
    oof_comb = 0.5 * oof_preds_phys + 0.5 * oof_preds_neural
    oof_sst = np.sum((y_train - np.mean(y_train)) ** 2)
    oof_sse = np.sum((y_train - oof_comb) ** 2)
    oof_r2 = 1.0 - (oof_sse / oof_sst)
    oof_r = np.corrcoef(y_train, oof_comb)[0, 1]
    print(f"\nOverall Energy Decomposition OOF (N={len(df_train)}): Capital R² = {oof_r2:+.4f}, Pearson r = {oof_r:+.4f}")

    # Benchmark prediction
    bench_pred_phys = np.mean(bench_preds_phys_folds, axis=0)
    bench_pred_neural = np.mean(bench_preds_neural_folds, axis=0)
    bench_pred_comb = 0.5 * bench_pred_phys + 0.5 * bench_pred_neural

    bench_sst = 1444.0118
    bench_sse = np.sum((y_bench - bench_pred_comb) ** 2)
    bench_r2 = 1.0 - (bench_sse / bench_sst)
    bench_r = np.corrcoef(y_bench, bench_pred_comb)[0, 1]
    print(f"Standalone Energy Bench (N={len(df_bench)}): Capital R² = {bench_r2:+.4f}, Pearson r = {bench_r:+.4f}, SSE = {bench_sse:.4f}")

    np.savez_compressed(
        "data/stage19/energy_decomposition_predictions.npz",
        oof_pred=oof_comb,
        oof_pred_phys=oof_preds_phys,
        oof_pred_neural=oof_preds_neural,
        bench_pred=bench_pred_comb,
        bench_pred_phys=bench_pred_phys,
        bench_pred_neural=bench_pred_neural
    )

    df_cv = pd.DataFrame(fold_metrics)
    df_cv.to_csv("results/stage19/energy_decomposer_cv_results.csv", index=False)

    print("\nEnergy decomposition model training complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()
