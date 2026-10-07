"""
006_joint_geometry_chemistry.py
Stage 24 Script 006: Chemistry + Geometry Conditional Representations for Structural Prediction

Section 7 Requirements:
- Build explicit joint representations Z = GeometryRepresentation (+) MutationChemistry:
  1. Concatenation + Linear Head
  2. Gated Fusion
  3. FiLM-style conditioning (Chemistry modulates Geometry via scale & shift)
  4. Cross-Attention between mutation chemistry and geometric features
- Modest model capacity, strictly trained on training fold partitions
- Evaluated under 5-Fold Family-Grouped CV and 5-Fold WT-Complex CV
- Output: results/stage24/STAGE24_JOINT_GEOMETRY_CHEMISTRY.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage24"

# --- Fusion Modules ---

class ConcatFusionNet(nn.Module):
    def __init__(self, geom_dim, chem_dim, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(geom_dim + chem_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, z_geom, z_chem):
        z = torch.cat([z_geom, z_chem], dim=-1)
        return self.net(z).squeeze(-1)

class GatedFusionNet(nn.Module):
    def __init__(self, geom_dim, chem_dim, hidden_dim=32):
        super().__init__()
        self.proj_geom = nn.Linear(geom_dim, hidden_dim)
        self.proj_chem = nn.Linear(chem_dim, hidden_dim)
        self.gate_fc = nn.Linear(hidden_dim * 2, hidden_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, z_geom, z_chem):
        h_g = self.proj_geom(z_geom)
        h_c = self.proj_chem(z_chem)
        gate = torch.sigmoid(self.gate_fc(torch.cat([h_g, h_c], dim=-1)))
        fused = gate * h_g + (1.0 - gate) * h_c
        return self.head(fused).squeeze(-1)

class FiLMFusionNet(nn.Module):
    def __init__(self, geom_dim, chem_dim, hidden_dim=32):
        super().__init__()
        self.proj_geom = nn.Linear(geom_dim, hidden_dim)
        self.film_gen = nn.Linear(chem_dim, hidden_dim * 2) # gamma and beta
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, z_geom, z_chem):
        h_g = self.proj_geom(z_geom)
        film_params = self.film_gen(z_chem)
        gamma, beta = torch.chunk(film_params, 2, dim=-1)
        h_film = (1.0 + gamma) * h_g + beta
        return self.head(h_film).squeeze(-1)

class CrossAttentionFusionNet(nn.Module):
    def __init__(self, geom_dim, chem_dim, hidden_dim=32):
        super().__init__()
        self.proj_geom = nn.Linear(geom_dim, hidden_dim)
        self.proj_chem = nn.Linear(chem_dim, hidden_dim)
        self.mha = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=2, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, z_geom, z_chem):
        # Chem as Query (1 token), Geom as Key/Value (1 token)
        q = self.proj_chem(z_chem).unsqueeze(1)
        k = self.proj_geom(z_geom).unsqueeze(1)
        attn_out, _ = self.mha(q, k, k)
        return self.head(attn_out.squeeze(1)).squeeze(-1)

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-8 else 0.0
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4),
        'R2': round(r2, 4),
        'Pearson_r': round(float(pr), 4),
        'Spearman_rho': round(float(sr), 4)
    }

def train_and_eval_fusion(model_cls, X_geom, X_chem, y_true, splits):
    N = len(y_true)
    oof_preds = np.zeros(N)

    for fold, (tr, te) in enumerate(splits):
        sc_g = StandardScaler()
        sc_c = StandardScaler()
        zg_tr = sc_g.fit_transform(X_geom[tr])
        zg_te = sc_g.transform(X_geom[te])
        zc_tr = sc_c.fit_transform(X_chem[tr])
        zc_te = sc_c.transform(X_chem[te])

        zg_tr_t = torch.tensor(zg_tr, dtype=torch.float32)
        zc_tr_t = torch.tensor(zc_tr, dtype=torch.float32)
        y_tr_t = torch.tensor(y_true[tr], dtype=torch.float32)

        zg_te_t = torch.tensor(zg_te, dtype=torch.float32)
        zc_te_t = torch.tensor(zc_te, dtype=torch.float32)

        torch.manual_seed(42 + fold)
        model = model_cls(geom_dim=X_geom.shape[1], chem_dim=X_chem.shape[1], hidden_dim=32)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)

        model.train()
        for ep in range(35):
            optimizer.zero_grad()
            p = model(zg_tr_t, zc_tr_t)
            loss = F.smooth_l1_loss(p, y_tr_t)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            p_te = model(zg_te_t, zc_te_t)
            oof_preds[te] = np.maximum(0.0, p_te.cpu().numpy())

    return compute_metrics(y_true, oof_preds)

def main():
    print("=" * 80)
    print("STAGE 24 - SCRIPT 006: JOINT CHEMISTRY + GEOMETRY CONDITIONAL REPRESENTATIONS")
    print("=" * 80)

    dataset_p = RESULTS_DIR / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet"
    df = pd.read_parquet(dataset_p)
    N = len(df)
    y_true = df['y_true_deformation'].values

    # Define geometry and chemistry feature subsets
    chem_feature_names = [
        'regime_delta_charge', 'regime_delta_charge_abs', 'regime_is_charge_change',
        'regime_delta_vol', 'regime_delta_vol_abs', 'regime_is_large_volume',
        'regime_delta_hydro', 'regime_is_aromatic_change', 'regime_delta_mw',
        'regime_delta_polarity', 'regime_is_conservative'
    ]
    geom_feature_names = [
        'regime_dna_min_dist', 'regime_is_direct_contact', 'regime_is_near_interface', 'regime_is_distal',
        'regime_interface_total_contacts', 'regime_residue_depth', 'regime_solvent_exposure',
        'regime_is_buried', 'regime_is_exposed', 'regime_b_factor', 'regime_packing_8A',
        'regime_contact_density', 'regime_major_groove_width'
    ]

    fusion_architectures = {
        'Fusion_1_Concat_Linear': ConcatFusionNet,
        'Fusion_2_Gated_Mixture': GatedFusionNet,
        'Fusion_3_FiLM_Conditioned': FiLMFusionNet,
        'Fusion_4_Cross_Attention': CrossAttentionFusionNet
    }

    protocols = [
        ('Family_Grouped_CV', 'fam', df['protein_family'].values),
        ('WT_Complex_CV', 'wt', df['WT_PDB'].values)
    ]

    records = []

    for proto_name, prefix, groups in protocols:
        print(f"\n--- Protocol: {proto_name} ---")
        gkf = GroupKFold(n_splits=5)
        splits = list(gkf.split(df, groups=groups))

        # Include model predictions & uncertainties in geometry context
        prefix_geom_cols = geom_feature_names + [f'{prefix}_pred_v0', f'{prefix}_pred_g4', f'{prefix}_sigma_v0', f'{prefix}_sigma_g4']
        X_geom = df[prefix_geom_cols].values
        X_chem = df[chem_feature_names].values

        for name, cls in fusion_architectures.items():
            mets = train_and_eval_fusion(cls, X_geom, X_chem, y_true, splits)
            print(f"  {name:28s} | R2={mets['R2']:+.4f} | MAE={mets['MAE']:.4f} A | r={mets['Pearson_r']:+.4f}")
            records.append({
                'protocol': proto_name,
                'architecture': name,
                'N': N,
                **mets,
                'Delta_R2_vs_V0': round(mets['R2'] - (0.2409 if prefix == 'fam' else 0.4239), 4)
            })

    df_res = pd.DataFrame(records)
    out_csv = RESULTS_DIR / "STAGE24_JOINT_GEOMETRY_CHEMISTRY.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Joint geometry-chemistry benchmark saved to {out_csv}")

if __name__ == "__main__":
    main()
