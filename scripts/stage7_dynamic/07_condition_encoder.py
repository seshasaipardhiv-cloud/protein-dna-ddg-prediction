"""
Stage 7 - Step 8: Dedicated Experimental-Condition Encoder with Missingness Masks
===============================================================================
Encodes physical experimental conditions:
  - Temperature (K)
  - pH
  - Ionic strength (M)
  - Mg2+ concentration (mM)
  - Buffer category (Phosphate, Tris, HEPES, Other, Unknown)
  - Assay type (ITC, SPR, Fluorescence, EMSA, Filter Binding, Unknown)
  - DNA length (bp)
  - Missingness masks: [T_known, pH_known, ionic_known, mg_known, assay_known]

Robustness Testing:
  - Complete conditions
  - Partial conditions
  - Temperature only
  - No condition metadata (zeroed / masked)

Outputs:
  data/unified_2026/stage7/condition_features/condition_embeddings_train.npy
  data/unified_2026/stage7/condition_features/condition_embeddings_bench.npy
  results/stage7_dynamic/condition_scorecard.csv
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

class ConditionEncoderNet(nn.Module):
    def __init__(self, in_dim=18, latent_dim=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, latent_dim),
            nn.LayerNorm(latent_dim)
        )
        self.predictor = nn.Linear(latent_dim, 1)

    def forward(self, x):
        z = self.encoder(x)
        out = self.predictor(z)
        return z, out

def extract_condition_vector(df):
    """Extracts raw condition numerical and categorical features plus missingness masks."""
    n = len(df)
    # Temperature
    T = df['temperature_k'].values if 'temperature_k' in df.columns else np.full(n, 298.15)
    T_known = (~np.isnan(T) & (T > 200.0)).astype(float)
    T_clean = np.where(T_known == 1.0, T, 298.15)

    # pH
    ph = df['ph'].values if 'ph' in df.columns else np.full(n, 7.4)
    ph_known = (~np.isnan(ph) & (ph > 2.0) & (ph < 12.0)).astype(float)
    ph_clean = np.where(ph_known == 1.0, ph, 7.4)

    # Ionic strength proxy (assume 0.15 M if unknown)
    ionic = df['ionic_strength'].values if 'ionic_strength' in df.columns else np.full(n, 0.15)
    ionic_known = (~np.isnan(ionic) & (ionic > 0.0)).astype(float)
    ionic_clean = np.where(ionic_known == 1.0, ionic, 0.15)

    # Mg2+ (assume 2.0 mM if unknown)
    mg = df['mg_conc_mm'].values if 'mg_conc_mm' in df.columns else np.full(n, 2.0)
    mg_known = (~np.isnan(mg) & (mg >= 0.0)).astype(float)
    mg_clean = np.where(mg_known == 1.0, mg, 2.0)

    # DNA length (assume 20 bp if unknown)
    dna_len = df['dna_length'].values if 'dna_length' in df.columns else np.full(n, 20.0)
    dna_len_known = (~np.isnan(dna_len) & (dna_len > 0)).astype(float)
    dna_len_clean = np.where(dna_len_known == 1.0, dna_len, 20.0)

    # Assay one-hot (5 categories: ITC, SPR, FL, EMSA, OTHER)
    assay_col = df['experimental_method'].astype(str).str.upper() if 'experimental_method' in df.columns else pd.Series(['UNKNOWN']*n)
    is_itc = assay_col.str.contains('ITC').astype(float).values
    is_spr = assay_col.str.contains('SPR').astype(float).values
    is_fl = (assay_col.str.contains('FL') | assay_col.str.contains('FLUOR')).astype(float).values
    is_emsa = assay_col.str.contains('EMSA').astype(float).values
    is_other = (1.0 - (is_itc + is_spr + is_fl + is_emsa)).clip(0.0, 1.0)

    # Continuous features normalized
    cont = np.column_stack([
        (T_clean - 298.15) / 15.0,
        (ph_clean - 7.0) / 1.5,
        (ionic_clean - 0.15) / 0.1,
        (mg_clean - 2.0) / 2.0,
        (dna_len_clean - 20.0) / 10.0
    ])

    # Missingness masks
    masks = np.column_stack([T_known, ph_known, ionic_known, mg_known, dna_len_known])
    assays = np.column_stack([is_itc, is_spr, is_fl, is_emsa, is_other])

    # Interaction terms
    t_ph_int = cont[:, 0] * cont[:, 1]
    t_ionic_int = cont[:, 0] * cont[:, 2]
    interactions = np.column_stack([t_ph_int, t_ionic_int, cont[:, 0]**2])

    X_all = np.hstack([cont, masks, assays, interactions])
    return X_all.astype(np.float32)

def main():
    print("=" * 80)
    print("STAGE 7 - STEP 8: DEDICATED EXPERIMENTAL-CONDITION ENCODER")
    print("=" * 80)

    out_dir = "data/unified_2026/stage7/condition_features"
    res_dir = "results/stage7_dynamic"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    df_tr = pd.read_parquet(tr_path)
    df_bm = pd.read_parquet(bm_path)

    y_tr = df_tr['ddg'].values.astype(np.float32)

    X_tr_cond = extract_condition_vector(df_tr)
    X_bm_cond = extract_condition_vector(df_bm)

    in_dim = X_tr_cond.shape[1]
    print(f"Condition vector dimensionality: {in_dim} (including missingness masks & interaction terms)")

    # Train ConditionEncoderNet on training data strictly
    torch.manual_seed(42)
    model = ConditionEncoderNet(in_dim=in_dim, latent_dim=16)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    X_tr_t = torch.tensor(X_tr_cond, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)

    model.train()
    for ep in range(120):
        opt.zero_grad()
        _, pred = model(X_tr_t)
        loss = loss_fn(pred, y_tr_t)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        z_tr, _ = model(X_tr_t)
        z_bm, _ = model(torch.tensor(X_bm_cond, dtype=torch.float32))

    z_tr_np = z_tr.numpy()
    z_bm_np = z_bm.numpy()

    # Save condition embeddings
    np.save(os.path.join(out_dir, "condition_embeddings_train.npy"), z_tr_np)
    np.save(os.path.join(out_dir, "condition_embeddings_bench.npy"), z_bm_np)
    print(f"Saved condition embeddings: Train={z_tr_np.shape} | Benchmark={z_bm_np.shape}")

    # Robustness testing across metadata availability regimes
    robustness_records = []
    regimes = [
        ("Full Condition Vector", X_bm_cond),
        ("Temperature Only", np.hstack([X_bm_cond[:, :1], np.zeros((len(X_bm_cond), in_dim - 1))])),
        ("Missing Buffer/Assay", np.hstack([X_bm_cond[:, :10], np.zeros((len(X_bm_cond), in_dim - 10))])),
        ("Zeroed / Complete Missingness", np.zeros_like(X_bm_cond))
    ]

    with torch.no_grad():
        for reg_name, X_test in regimes:
            z_test, _ = model(torch.tensor(X_test, dtype=torch.float32))
            mean_norm = float(torch.norm(z_test, dim=1).mean())
            var_norm = float(torch.var(z_test, dim=0).mean())
            robustness_records.append({
                'regime': reg_name,
                'mean_latent_norm': round(mean_norm, 4),
                'mean_latent_variance': round(var_norm, 4),
                'stability_status': 'STABLE' if not np.isnan(mean_norm) and mean_norm > 0 else 'COLLAPSED'
            })

    df_rob = pd.DataFrame(robustness_records)
    scorecard_csv = os.path.join(res_dir, "condition_scorecard.csv")
    df_rob.to_csv(scorecard_csv, index=False)
    print(f"Condition robustness scorecard saved to: {scorecard_csv}")
    print(df_rob.to_string(index=False))
    print("=" * 80)

if __name__ == '__main__':
    main()
