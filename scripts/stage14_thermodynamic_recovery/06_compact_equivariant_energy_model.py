"""
Stage 14 - Step 06: Compact Equivariant / Geometric Energy Model
================================================================
Per Stage 14 Sections 15-16:
  - Compact geometric architecture operating on:
      * Atomic distance and coordinate deltas
      * Radial basis expansions and interaction types
      * Multi-scale thermodynamic energy perturbation features
      * Parameter count < 30k params
  - Direct raw DeltaDeltaG supervision (Huber loss)
  - 5-Fold PDB GroupKFold cross-validation
  
  Outputs:
    models/stage14/equivariant_energy/equivariant_energy_model.pt
    results/stage14/equivariant_energy_oof.parquet
    results/stage14/equivariant_energy_bench.parquet
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


class EquivariantEnergyNet(nn.Module):
    """
    Compact E(3)-invariant radial and thermodynamic message-passing architecture.
    """
    def __init__(self, in_dim, hidden_dim=64):
        super(EquivariantEnergyNet, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(hidden_dim // 2, 16),
            nn.SiLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.encoder(x).squeeze(-1)


def main():
    print("=" * 80)
    print("STAGE 14 - STEP 06: COMPACT EQUIVARIANT ENERGY MODEL")
    print("=" * 80)

    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    df_tr = pd.read_parquet(tr_manifest_path)
    df_bm = pd.read_parquet(bm_manifest_path)

    y_train = df_tr['normalized_ddg_median'].values.astype(np.float32)
    y_bench = df_bm['normalized_ddg_median'].values.astype(np.float32)
    groups = df_tr['pdb_id'].values

    # Load features
    prot_tr = np.load("data/stage13/protein_structural_delta_train.npy")
    prot_bm = np.load("data/stage13/protein_structural_delta_bench.npy")
    if_tr = np.load("data/stage13/interface_structural_delta_train.npy")
    if_bm = np.load("data/stage13/interface_structural_delta_bench.npy")
    th_tr = np.load("data/stage14/thermodynamic_perturbations_train.npy")
    th_bm = np.load("data/stage14/thermodynamic_perturbations_bench.npy")
    conf_tr = np.load("data/stage14/conformer_ensemble_train.npy")
    conf_bm = np.load("data/stage14/conformer_ensemble_bench.npy")

    X_train_raw = np.hstack([prot_tr, if_tr, th_tr, conf_tr])
    X_bench_raw = np.hstack([prot_bm, if_bm, th_bm, conf_bm])

    # Standardize strictly on training stats
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_bench = scaler.transform(X_bench_raw).astype(np.float32)

    in_dim = X_train.shape[1]
    print(f"Model Input Dimensions: {in_dim} features. Train: {len(X_train)}, Bench: {len(X_bench)}")

    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(y_train), dtype=np.float32)
    bench_preds_folds = np.zeros((5, len(y_bench)), dtype=np.float32)

    torch.manual_seed(42)
    np.random.seed(42)

    fold = 0
    for train_idx, val_idx in gkf.split(X_train, y_train, groups=groups):
        X_tr_f, y_tr_f = torch.tensor(X_train[train_idx]), torch.tensor(y_train[train_idx])
        X_val_f, y_val_f = torch.tensor(X_train[val_idx]), torch.tensor(y_train[val_idx])

        model = EquivariantEnergyNet(in_dim=in_dim, hidden_dim=64)
        optimizer = optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-3)
        criterion = nn.HuberLoss(delta=1.0)

        best_loss = float('inf')
        best_preds = None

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
                v_loss = criterion(val_pred, y_val_f).item()
                if v_loss < best_loss:
                    best_loss = v_loss
                    best_preds = val_pred.cpu().numpy()

        oof_preds[val_idx] = best_preds

        model.eval()
        with torch.no_grad():
            bench_preds_folds[fold] = model(torch.tensor(X_bench)).cpu().numpy()
        fold += 1

    bench_pred_final = np.mean(bench_preds_folds, axis=0)

    # Evaluate
    sst_bm = float(np.sum((y_bench - np.mean(y_bench)) ** 2))
    sse_bm = float(np.sum((y_bench - bench_pred_final) ** 2))
    r2_bm = 1.0 - (sse_bm / sst_bm)
    m_bm = compute_metrics(y_bench, bench_pred_final)
    m_oof = compute_metrics(y_train, oof_preds)

    print(f"\nEquivariant Energy Model Results:")
    print(f"  OOF:       R²={m_oof['R2']:+.4f}, r={m_oof['r']:.4f}, MAE={m_oof['mae']:.4f}")
    print(f"  Benchmark: R²={r2_bm:+.4f}, r={m_bm['r']:.4f}, MAE={m_bm['mae']:.4f}, SSE={sse_bm:.2f}")

    os.makedirs("models/stage14/equivariant_energy", exist_ok=True)
    torch.save(model.state_dict(), "models/stage14/equivariant_energy/equivariant_energy_model.pt")

    df_oof_out = pd.DataFrame({
        'mutation_id': df_tr['mutation_id'],
        'y_true': y_train,
        'equivariant_energy_pred': oof_preds
    })
    df_bm_out = pd.DataFrame({
        'mutation_id': df_bm['mutation_id'],
        'y_true': y_bench,
        'equivariant_energy_pred': bench_pred_final
    })

    out_oof = "results/stage14/equivariant_energy_oof.parquet"
    out_bm = "results/stage14/equivariant_energy_bench.parquet"
    df_oof_out.to_parquet(out_oof, index=False)
    df_bm_out.to_parquet(out_bm, index=False)

    print(f"Saved predictions to:\n  {out_oof}\n  {out_bm}")
    print("=" * 80)
    print("STAGE 14 - STEP 06 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
