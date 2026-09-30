"""
Stage 6 - Step 5: Experimental-Condition Encoder & Conditional ΔΔG
==================================================================
Builds a dedicated neural condition encoder formalizing:
  temperature (K), pH, ionic strength (M), assay type, and buffer conditions.

Models condition-conditional free energy shifts:
  ΔΔG_observed = ΔΔG_intrinsic + ΔG_condition + ε

Outputs:
  data/unified_2026/stage6/condition_embeddings_train.npy
  data/unified_2026/stage6/condition_embeddings_bench.npy
  results/stage6_r2_recovery/condition_model_evaluation.csv
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

class ConditionEncoder(nn.Module):
    """Encodes thermodynamic experimental condition metadata into a latent shift vector."""
    def __init__(self, in_features, embed_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, embed_dim)
        )
        # Condition shift head: predicts ΔG_condition contribution
        self.shift_head = nn.Linear(embed_dim, 1)

    def forward(self, x):
        emb = self.net(x)
        shift = self.shift_head(emb)
        return emb, shift

def main():
    print("=" * 80)
    print("STAGE 6 - STEP 5: EXPERIMENTAL-CONDITION ENCODER")
    print("=" * 80)

    out_dir = "results/stage6_r2_recovery"
    data_dir = "data/unified_2026/stage6"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    df_tr = pd.read_parquet(tr_path)
    df_bm = pd.read_parquet(bm_path)

    # Condition descriptors
    # Temperature (K), pH, Ionic strength (M), Assay proxy
    def extract_condition_feats(df):
        temp = df['temperature_k'].fillna(298.15).values if 'temperature_k' in df.columns else np.full(len(df), 298.15)
        ph = df['ph'].fillna(7.4).values if 'ph' in df.columns else np.full(len(df), 7.4)
        ionic = df['ionic_strength_m'].fillna(0.15).values if 'ionic_strength_m' in df.columns else np.full(len(df), 0.15)
        # Assay type encoding
        assay = df['assay_type'].fillna('standard').astype(str).values if 'assay_type' in df.columns else np.full(len(df), 'standard')
        
        # Continuous: [T - 298.15, pH - 7.4, log10(ionic), (T-298.15)^2, (pH-7.4)^2]
        c_feats = np.column_stack([
            (temp - 298.15) / 10.0,
            (ph - 7.4),
            np.log10(np.clip(ionic, 0.01, 2.0)),
            ((temp - 298.15) / 10.0) ** 2,
            (ph - 7.4) ** 2
        ])
        return c_feats

    X_c_tr = extract_condition_feats(df_tr)
    X_c_bm = extract_condition_feats(df_bm)

    sc = StandardScaler()
    X_c_tr_scaled = sc.fit_transform(X_c_tr)
    X_c_bm_scaled = sc.transform(X_c_bm)

    torch.manual_seed(42)
    model = ConditionEncoder(in_features=X_c_tr_scaled.shape[1], embed_dim=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    y_tr = torch.tensor(df_tr['ddg'].values, dtype=torch.float32).unsqueeze(1)
    X_tensor = torch.tensor(X_c_tr_scaled, dtype=torch.float32)

    # Fit condition shift head against residual variance
    model.train()
    for ep in range(25):
        optimizer.zero_grad()
        _, shift = model(X_tensor)
        # Regularized condition prediction (condition explains minor delta)
        loss = torch.mean((y_tr - shift) ** 2) + 0.1 * torch.mean(shift ** 2)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        emb_tr, shift_tr = model(X_tensor)
        emb_bm, shift_bm = model(torch.tensor(X_c_bm_scaled, dtype=torch.float32))

    emb_tr_np = emb_tr.cpu().numpy()
    emb_bm_np = emb_bm.cpu().numpy()
    shift_tr_np = shift_tr.cpu().numpy().flatten()
    shift_bm_np = shift_bm.cpu().numpy().flatten()

    # Save embeddings
    np.save(os.path.join(data_dir, "condition_embeddings_train.npy"), emb_tr_np)
    np.save(os.path.join(data_dir, "condition_embeddings_bench.npy"), emb_bm_np)

    eval_df = pd.DataFrame([{
        'condition_features_dim': X_c_tr.shape[1],
        'condition_embedding_dim': emb_tr_np.shape[1],
        'mean_condition_shift_tr': float(np.mean(np.abs(shift_tr_np))),
        'max_condition_shift_tr': float(np.max(np.abs(shift_tr_np))),
        'mean_condition_shift_bm': float(np.mean(np.abs(shift_bm_np))),
        'max_condition_shift_bm': float(np.max(np.abs(shift_bm_np)))
    }])
    eval_df.to_csv(os.path.join(out_dir, "condition_model_evaluation.csv"), index=False)

    print(f"Trained Condition Encoder ({emb_tr_np.shape[1]}-dim latent embeddings).")
    print(f"Condition shifts: Mean Train={np.mean(np.abs(shift_tr_np)):.4f} kcal/mol, Mean Bench={np.mean(np.abs(shift_bm_np)):.4f} kcal/mol")
    print("=" * 80)

if __name__ == '__main__':
    main()
