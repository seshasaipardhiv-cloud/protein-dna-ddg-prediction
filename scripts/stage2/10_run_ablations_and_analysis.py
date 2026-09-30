"""
Stage 2 - Step 10: Ablations Suite & Detailed Error Analysis
Executes:
  1. Homology Ablation: Train on 820 strict non-homologous mutations vs 1,180 full pool.
  2. Training-Data Scaling: Performance curve across training data regimes.
  3. Modality Ablation: 9-level matrix evaluated on the frozen benchmark.
  4. Post-Hoc Error Analysis: Residual analysis by biochemical & structural strata.

Saves:
  - results/stage2/homology_ablation.csv
  - results/stage2/training_data_scaling.csv
  - results/stage2/modality_ablation.csv
  - results/stage2/error_analysis_stratification.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.stdout.reconfigure(line_buffering=True)
torch.manual_seed(42)
np.random.seed(42)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage2.train_models import (
    ESMOnlyModel, StructureOnlyModel, DeltaStructureModel, PhysicsMLPModel,
    ConcatenationModel, UnifiedCrossAttentionModel, compute_metrics
)

# BLOSUM62 simplified substitution matrix for conservative classification
CONSERVATIVE_PAIRS = {
    ('I', 'L'), ('L', 'I'), ('V', 'I'), ('I', 'V'), ('V', 'L'), ('L', 'V'),
    ('K', 'R'), ('R', 'K'), ('D', 'E'), ('E', 'D'), ('N', 'Q'), ('Q', 'N'),
    ('S', 'T'), ('T', 'S'), ('F', 'Y'), ('Y', 'F'), ('F', 'W'), ('W', 'F'),
    ('Y', 'W'), ('W', 'Y'), ('A', 'V'), ('V', 'A')
}

class FlexibleConcatModel(nn.Module):
    def __init__(self, use_esm=True, use_wt=True, use_delta=True, use_phys=True, hidden_dim=128):
        super().__init__()
        self.use_esm = use_esm
        self.use_wt = use_wt
        self.use_delta = use_delta
        self.use_phys = use_phys
        total_dim = (1280 if use_esm else 0) + (64 if use_wt else 0) + (448 if use_delta else 0) + (38 if use_phys else 0)
        self.net = nn.Sequential(
            nn.Linear(total_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
    def forward(self, x_esm, x_wt, x_delta, x_phys):
        parts = []
        if self.use_esm: parts.append(x_esm)
        if self.use_wt: parts.append(x_wt)
        if self.use_delta: parts.append(x_delta)
        if self.use_phys: parts.append(x_phys)
        x = torch.cat(parts, dim=-1)
        return self.net(x).squeeze(-1)

def train_and_eval_model(model_cls, model_kwargs, X_esm_tr, X_wt_tr, X_delta_tr, X_phys_tr, y_tr,
                         X_esm_bm, X_wt_bm, X_delta_bm, X_phys_bm, y_bm, epochs=50, lr=1e-3):
    scaler = StandardScaler()
    X_phys_tr_scaled = scaler.fit_transform(X_phys_tr)
    X_phys_bm_scaled = scaler.transform(X_phys_bm)

    t_esm_tr = torch.tensor(X_esm_tr, dtype=torch.float32)
    t_wt_tr = torch.tensor(X_wt_tr, dtype=torch.float32)
    t_delta_tr = torch.tensor(X_delta_tr, dtype=torch.float32)
    t_phys_tr = torch.tensor(X_phys_tr_scaled, dtype=torch.float32)
    t_y_tr = torch.tensor(y_tr, dtype=torch.float32)

    t_esm_bm = torch.tensor(X_esm_bm, dtype=torch.float32)
    t_wt_bm = torch.tensor(X_wt_bm, dtype=torch.float32)
    t_delta_bm = torch.tensor(X_delta_bm, dtype=torch.float32)
    t_phys_bm = torch.tensor(X_phys_bm_scaled, dtype=torch.float32)

    train_ds = TensorDataset(t_esm_tr, t_wt_tr, t_delta_tr, t_phys_tr, t_y_tr)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    model = model_cls(**model_kwargs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.HuberLoss(delta=1.0)

    model.train()
    for _ in range(epochs):
        for b_esm, b_wt, b_delta, b_phys, b_y in train_loader:
            optimizer.zero_grad()
            pred = model(b_esm, b_wt, b_delta, b_phys)
            loss = criterion(pred, b_y)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds_bm = model(t_esm_bm, t_wt_bm, t_delta_bm, t_phys_bm).cpu().numpy()

    return preds_bm, compute_metrics(y_bm, preds_bm)

def main():
    print("================================================================================")
    print("STAGE 2 - STEP 10: ABLATIONS SUITE & POST-HOC ERROR STRATIFICATION")
    print("================================================================================")

    # 1. Load Data
    tr_data = np.load("data/stage2_features/stage2_master_train_features.npz")
    bm_data = np.load("data/stage2_features/stage2_master_benchmark_features.npz")

    df_train_meta = pd.read_csv("data/expanded/expanded_train_pool.csv")
    non_homol_mask = (df_train_meta['is_high_homology_80pct'] == False).values

    X_esm_tr = tr_data['esm_feats']
    X_wt_tr = tr_data['wt_graph_feats']
    X_delta_tr = tr_data['multiscale_graph_feats']
    X_phys_tr = tr_data['phys_feats']
    y_tr = tr_data['y']

    X_esm_bm = bm_data['esm_feats']
    X_wt_bm = bm_data['wt_graph_feats']
    X_delta_bm = bm_data['multiscale_graph_feats']
    X_phys_bm = bm_data['phys_feats']
    y_bm = bm_data['y']
    bm_ckeys = bm_data['canon_keys']

    # ==============================================================================
    # A. Homology Ablation
    # ==============================================================================
    print("\n--- Running Critical Homology Ablation ---")
    # Exp 1: All 1,180 mutations
    _, metrics_full = train_and_eval_model(
        UnifiedCrossAttentionModel,
        {'esm_dim': 1280, 'wt_dim': 64, 'delta_dim': 448, 'phys_dim': 38, 'd_model': 128, 'num_heads': 4},
        X_esm_tr, X_wt_tr, X_delta_tr, X_phys_tr, y_tr,
        X_esm_bm, X_wt_bm, X_delta_bm, X_phys_bm, y_bm
    )
    print(f"  Full Pool (N=1180): Pearson r={metrics_full['Pearson_r']:.4f}, R2={metrics_full['R2']:.4f}, MAE={metrics_full['MAE']:.4f}")

    # Exp 2: 820 strict non-homologous mutations (<80% sequence identity to benchmark)
    _, metrics_non_homol = train_and_eval_model(
        UnifiedCrossAttentionModel,
        {'esm_dim': 1280, 'wt_dim': 64, 'delta_dim': 448, 'phys_dim': 38, 'd_model': 128, 'num_heads': 4},
        X_esm_tr[non_homol_mask], X_wt_tr[non_homol_mask], X_delta_tr[non_homol_mask], X_phys_tr[non_homol_mask], y_tr[non_homol_mask],
        X_esm_bm, X_wt_bm, X_delta_bm, X_phys_bm, y_bm
    )
    print(f"  Non-Homologous (<80% ID, N=820): Pearson r={metrics_non_homol['Pearson_r']:.4f}, R2={metrics_non_homol['R2']:.4f}, MAE={metrics_non_homol['MAE']:.4f}")

    df_homol = pd.DataFrame([
        {
            'Experiment': 'Full Expanded Pool',
            'Training_N': len(y_tr),
            'Training_PDBs': len(set(tr_data['pdb_ids'])),
            'Benchmark_N': 976,
            'Pearson_r': metrics_full['Pearson_r'],
            'Spearman_rho': metrics_full['Spearman_rho'],
            'R2': metrics_full['R2'],
            'MAE': metrics_full['MAE'],
            'RMSE': metrics_full['RMSE']
        },
        {
            'Experiment': 'Strict Non-Homologous (<80% identity)',
            'Training_N': int(np.sum(non_homol_mask)),
            'Training_PDBs': len(set(tr_data['pdb_ids'][non_homol_mask])),
            'Benchmark_N': 976,
            'Pearson_r': metrics_non_homol['Pearson_r'],
            'Spearman_rho': metrics_non_homol['Spearman_rho'],
            'R2': metrics_non_homol['R2'],
            'MAE': metrics_non_homol['MAE'],
            'RMSE': metrics_non_homol['RMSE']
        }
    ])
    out_homol_csv = "results/stage2/homology_ablation.csv"
    df_homol.to_csv(out_homol_csv, index=False)
    print(f"[SAVED] Homology ablation saved to: {out_homol_csv}")

    # ==============================================================================
    # B. Training-Data Scaling
    # ==============================================================================
    print("\n--- Running Training-Data Scaling Ablation ---")
    np.random.seed(42)
    half_idx = np.random.choice(len(y_tr), size=len(y_tr) // 2, replace=False)
    _, metrics_half = train_and_eval_model(
        UnifiedCrossAttentionModel,
        {'esm_dim': 1280, 'wt_dim': 64, 'delta_dim': 448, 'phys_dim': 38, 'd_model': 128, 'num_heads': 4},
        X_esm_tr[half_idx], X_wt_tr[half_idx], X_delta_tr[half_idx], X_phys_tr[half_idx], y_tr[half_idx],
        X_esm_bm, X_wt_bm, X_delta_bm, X_phys_bm, y_bm
    )
    df_scale = pd.DataFrame([
        {'Regime': 'Half Expanded Pool (50%)', 'N_Train': len(half_idx), 'Pearson_r': metrics_half['Pearson_r'], 'R2': metrics_half['R2'], 'MAE': metrics_half['MAE']},
        {'Regime': 'Strict Non-Homologous (<80% ID)', 'N_Train': int(np.sum(non_homol_mask)), 'Pearson_r': metrics_non_homol['Pearson_r'], 'R2': metrics_non_homol['R2'], 'MAE': metrics_non_homol['MAE']},
        {'Regime': 'Full Expanded Pool (100%)', 'N_Train': len(y_tr), 'Pearson_r': metrics_full['Pearson_r'], 'R2': metrics_full['R2'], 'MAE': metrics_full['MAE']}
    ])
    out_scale_csv = "results/stage2/training_data_scaling.csv"
    df_scale.to_csv(out_scale_csv, index=False)
    print(f"[SAVED] Training-data scaling saved to: {out_scale_csv}")
    # --------------------------------------------------------------------------
    # C. Modality Ablation Matrix
    # --------------------------------------------------------------------------
    print("\n--- Running 9-Level Modality Ablation Matrix on Frozen Benchmark ---")
    modality_configs = [
        ('1. ESM Only', ESMOnlyModel, {'in_dim': 1280, 'hidden_dim': 128}),
        ('2. Structure Only', StructureOnlyModel, {'in_dim': 64, 'hidden_dim': 64}),
        ('3. Delta-Structure Only', DeltaStructureModel, {'in_dim': 448, 'hidden_dim': 128}),
        ('4. Physics Only', PhysicsMLPModel, {'in_dim': 38, 'hidden_dim': 64}),
        ('5. ESM + WT Structure', FlexibleConcatModel, {'use_esm': True, 'use_wt': True, 'use_delta': False, 'use_phys': False, 'hidden_dim': 128}),
        ('6. ESM + Delta-Structure', FlexibleConcatModel, {'use_esm': True, 'use_wt': False, 'use_delta': True, 'use_phys': False, 'hidden_dim': 128}),
        ('7. Structure + Physics', FlexibleConcatModel, {'use_esm': False, 'use_wt': True, 'use_delta': True, 'use_phys': True, 'hidden_dim': 128}),
        ('8. Full Concatenation', FlexibleConcatModel, {'use_esm': True, 'use_wt': True, 'use_delta': True, 'use_phys': True, 'hidden_dim': 192}),
        ('9. Unified Cross-Attention Fusion', UnifiedCrossAttentionModel, {'esm_dim': 1280, 'wt_dim': 64, 'delta_dim': 448, 'phys_dim': 38, 'd_model': 128, 'num_heads': 4})
    ]

    modality_rows = []
    for mod_name, m_cls, m_kwargs in modality_configs:
        preds, m_res = train_and_eval_model(
            m_cls, m_kwargs, X_esm_tr, X_wt_tr, X_delta_tr, X_phys_tr, y_tr,
            X_esm_bm, X_wt_bm, X_delta_bm, X_phys_bm, y_bm
        )
        print(f"  {mod_name:35s}: Pearson r={m_res['Pearson_r']:.4f}, R2={m_res['R2']:.4f}, MAE={m_res['MAE']:.4f}")
        modality_rows.append({
            'Modality_Configuration': mod_name,
            'Evaluation_Set': 'Frozen 976 Benchmark',
            'Pearson_r': m_res['Pearson_r'],
            'Spearman_rho': m_res['Spearman_rho'],
            'R2': m_res['R2'],
            'MAE': m_res['MAE'],
            'RMSE': m_res['RMSE']
        })

    df_mod = pd.DataFrame(modality_rows)
    out_mod_csv = "results/stage2/modality_ablation.csv"
    df_mod.to_csv(out_mod_csv, index=False)
    print(f"[SAVED] Modality ablation matrix saved to: {out_mod_csv}")

    # ==============================================================================
    # D. Post-Hoc Error Analysis
    # ==============================================================================
    print("\n--- Running Post-Hoc Error Analysis on Frozen Benchmark ---")
    df_preds_bm = pd.read_csv("results/stage2/frozen_benchmark_predictions.csv")
    df_bm_meta = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")

    df_eval = pd.merge(df_preds_bm, df_bm_meta, left_on='canon_key', right_on='Entry_ID', how='left')
    # If Entry_ID didn't match directly, map via columns
    if df_eval['Dataset_WT'].isna().all():
        df_eval = pd.merge(df_preds_bm, df_bm_meta, left_on='canon_key',
                           right_on=df_bm_meta['PDB'].str.upper() + '_' + df_bm_meta['PDB_Chain'].astype(str) + '_' + df_bm_meta['PDB_Residue_Number'].astype(str) + '_' + df_bm_meta['Dataset_WT'] + '_' + df_bm_meta['Dataset_Mutant'],
                           how='left')

    df_eval['WT'] = df_eval['canon_key'].apply(lambda k: k.split('_')[-2])
    df_eval['MUT'] = df_eval['canon_key'].apply(lambda k: k.split('_')[-1])
    df_eval['is_conservative'] = df_eval.apply(lambda r: (r['WT'], r['MUT']) in CONSERVATIVE_PAIRS, axis=1)
    
    charge_map = {'R': 1, 'K': 1, 'D': -1, 'E': -1, 'H': 0.1}
    df_eval['d_charge'] = df_eval.apply(lambda r: charge_map.get(r['MUT'], 0) - charge_map.get(r['WT'], 0), axis=1)
    df_eval['is_charge_changing'] = df_eval['d_charge'] != 0
    df_eval['is_strong_ddg'] = np.abs(df_eval['true_ddg']) >= 1.0
    df_eval['is_destabilizing'] = df_eval['true_ddg'] < 0

    strata = [
        ('Overall Benchmark', df_eval),
        ('Conservative Mutation', df_eval[df_eval['is_conservative'] == True]),
        ('Non-Conservative Mutation', df_eval[df_eval['is_conservative'] == False]),
        ('Charge-Changing Mutation', df_eval[df_eval['is_charge_changing'] == True]),
        ('Charge-Preserving Mutation', df_eval[df_eval['is_charge_changing'] == False]),
        ('Strong Affinity Change (|ddG| >= 1.0)', df_eval[df_eval['is_strong_ddg'] == True]),
        ('Moderate/Weak Affinity Change (|ddG| < 1.0)', df_eval[df_eval['is_strong_ddg'] == False]),
        ('Destabilizing (ddG < 0)', df_eval[df_eval['is_destabilizing'] == True]),
        ('Stabilizing (ddG >= 0)', df_eval[df_eval['is_destabilizing'] == False])
    ]

    error_rows = []
    for s_name, s_df in strata:
        if len(s_df) < 5:
            continue
        m = compute_metrics(s_df['true_ddg'], s_df['predicted_ddg'])
        error_rows.append({
            'Stratum': s_name,
            'N': len(s_df),
            'Pearson_r': m['Pearson_r'],
            'Spearman_rho': m['Spearman_rho'],
            'R2': m['R2'],
            'MAE': m['MAE'],
            'RMSE': m['RMSE'],
            'Mean_True_ddG': round(float(s_df['true_ddg'].mean()), 3),
            'Mean_Pred_ddG': round(float(s_df['predicted_ddg'].mean()), 3),
            'Mean_Residual': round(float(s_df['residual'].mean()), 3)
        })

    df_err = pd.DataFrame(error_rows)
    out_err_csv = "results/stage2/error_analysis_stratification.csv"
    df_err.to_csv(out_err_csv, index=False)
    print(f"[SAVED] Error analysis stratification saved to: {out_err_csv}")

if __name__ == '__main__':
    main()
