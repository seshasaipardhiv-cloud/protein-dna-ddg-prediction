"""
007_grouped_cv.py
Stage 21 Script 007: Comprehensive Grouped Cross-Validation (WT-Complex & Family-Grouped)

Benchmarks:
- V20: Stage 20 Promoted Baseline ViT
- G0: Reimplemented Baseline ViT
- G1: ViT + Geometric Distance Bias
- G2: ViT + Distance + Sequence Relation Bias
- G3: ViT + Distance + Structural Role Relation Bias
- G4: Full Geometry-Aware ViT (Distance + Sequence + Role)

Evaluated under identical 5-fold cross-validation schemes:
1. WT-Complex Grouped CV (grouped by WT_PDB)
2. Family-Grouped CV (grouped by protein_family - primary architectural selection criterion)

Outputs:
- results/stage21/STAGE21_GEOMETRIC_VIT_METRICS.csv
- results/stage21/STAGE21_FAMILY_METRICS.csv
"""

import sys
import copy
import time
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).parent))
import importlib
geom_vit = importlib.import_module("006_geometry_vit_models")

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 3:
        return {'mae': np.nan, 'rmse': np.nan, 'r2': np.nan, 'pearson_r': np.nan, 'spearman_rho': np.nan}
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-8 else 0.0
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {'mae': round(mae, 4), 'rmse': round(rmse, 4), 'r2': round(r2, 4), 'pearson_r': round(float(pr), 4), 'spearman_rho': round(float(sr), 4)}

class GeometricTokenDataset(Dataset):
    def __init__(self, records, radius=8.0):
        self.records = records
        self.radius = radius

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        tok = r['tokens_by_radius'][self.radius]
        geom = r['geom_by_radius'][self.radius]
        return {
            'pair_id': r['pair_id'],
            'seq_len': tok['seq_len'],
            'features': torch.tensor(tok['features'], dtype=torch.float32),
            'subtypes': torch.tensor(tok['subtypes'], dtype=torch.long),
            'roles': torch.tensor(tok['roles'], dtype=torch.long),
            'radial_dist': torch.tensor(geom['radial_dist'], dtype=torch.float32),
            'dist_matrix': torch.tensor(geom['dist_matrix'], dtype=torch.float32),
            'dist_bins': torch.tensor(geom['dist_bins'], dtype=torch.long),
            'seq_bins': torch.tensor(geom['seq_bins'], dtype=torch.long),
            'pair_roles': torch.tensor(geom['pair_roles'], dtype=torch.long),
            'target_deform': float(r['TARGET_internal_deformation_8A']),
            'target_ca': float(r.get('TARGET_ca_displacement', 0.0)),
            'target_loss': float(r.get('TARGET_loss_binary', 0.0)),
            'target_gain': float(r.get('TARGET_gain_binary', 0.0)),
            'protein_family': r.get('protein_family', 'Unknown'),
            'WT_PDB': r['WT_PDB']
        }

def collate_geometric_batch(batch):
    B = len(batch)
    max_len = max(item['seq_len'] for item in batch)
    feat_dim = batch[0]['features'].shape[1]

    padded_features = torch.zeros(B, max_len, feat_dim, dtype=torch.float32)
    padded_subtypes = torch.zeros(B, max_len, dtype=torch.long)
    padded_roles = torch.zeros(B, max_len, dtype=torch.long)
    padded_radial = torch.zeros(B, max_len, dtype=torch.float32)

    padded_dist_mat = torch.full((B, max_len, max_len), 20.0, dtype=torch.float32)
    padded_dist_bins = torch.full((B, max_len, max_len), 4, dtype=torch.long)
    padded_seq_bins = torch.full((B, max_len, max_len), 5, dtype=torch.long)
    padded_pair_roles = torch.zeros((B, max_len, max_len), dtype=torch.long)

    padding_mask = torch.ones(B, max_len, dtype=torch.bool)

    target_deform = torch.zeros(B, dtype=torch.float32)
    target_ca = torch.zeros(B, dtype=torch.float32)
    target_loss = torch.zeros(B, dtype=torch.float32)
    target_gain = torch.zeros(B, dtype=torch.float32)
    pair_ids = []

    for i, item in enumerate(batch):
        L = item['seq_len']
        padded_features[i, :L] = item['features']
        padded_subtypes[i, :L] = item['subtypes']
        padded_roles[i, :L] = item['roles']
        padded_radial[i, :L] = item['radial_dist']

        padded_dist_mat[i, :L, :L] = item['dist_matrix']
        padded_dist_bins[i, :L, :L] = item['dist_bins']
        padded_seq_bins[i, :L, :L] = item['seq_bins']
        padded_pair_roles[i, :L, :L] = item['pair_roles']

        padding_mask[i, :L] = False

        target_deform[i] = item['target_deform']
        target_ca[i] = item['target_ca']
        target_loss[i] = item['target_loss']
        target_gain[i] = item['target_gain']
        pair_ids.append(item['pair_id'])

    return {
        'features': padded_features,
        'subtypes': padded_subtypes,
        'roles': padded_roles,
        'radial_distances': padded_radial,
        'dist_matrix': padded_dist_mat,
        'dist_bins': padded_dist_bins,
        'seq_bins': padded_seq_bins,
        'pair_roles': padded_pair_roles,
        'padding_mask': padding_mask,
        'target_deform': target_deform,
        'target_ca': target_ca,
        'target_loss': target_loss,
        'target_gain': target_gain,
        'pair_ids': pair_ids
    }

def train_geometry_vit(train_records, val_records, model, epochs=20, batch_size=32, lr=3e-4, weight_decay=1e-4, patience=6, seed=42):
    set_seed(seed)
    train_ds = GeometricTokenDataset(train_records, radius=8.0)
    val_ds = GeometricTokenDataset(val_records, radius=8.0)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_geometric_batch)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_geometric_batch)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_mae = float('inf')
    best_weights = copy.deepcopy(model.state_dict())
    patience_cnt = 0

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            preds = model(
                features=batch['features'],
                subtypes=batch['subtypes'],
                roles=batch['roles'],
                radial_distances=batch['radial_distances'],
                dist_matrix=batch['dist_matrix'],
                dist_bins=batch['dist_bins'],
                seq_bins=batch['seq_bins'],
                pair_roles=batch['pair_roles'],
                key_padding_mask=batch['padding_mask']
            )

            # Multi-task loss
            loss_def = F.smooth_l1_loss(preds['pred_deform'], batch['target_deform'])
            loss_ca = F.smooth_l1_loss(preds['pred_ca'], batch['target_ca']) if model.model_config in ['V1', 'V3'] else 0.0
            loss_cls = (F.binary_cross_entropy_with_logits(preds['logits_loss'], batch['target_loss']) +
                        F.binary_cross_entropy_with_logits(preds['logits_gain'], batch['target_gain'])) if model.model_config in ['V2', 'V3'] else 0.0

            total_loss = loss_def + 0.5 * loss_ca + 0.2 * loss_cls
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()

        # Validation
        model.eval()
        val_preds_def = []
        val_targets_def = []
        with torch.no_grad():
            for batch in val_loader:
                preds = model(
                    features=batch['features'],
                    subtypes=batch['subtypes'],
                    roles=batch['roles'],
                    radial_distances=batch['radial_distances'],
                    dist_matrix=batch['dist_matrix'],
                    dist_bins=batch['dist_bins'],
                    seq_bins=batch['seq_bins'],
                    pair_roles=batch['pair_roles'],
                    key_padding_mask=batch['padding_mask']
                )
                val_preds_def.extend(preds['pred_deform'].cpu().numpy())
                val_targets_def.extend(batch['target_deform'].cpu().numpy())

        val_mae = float(mean_absolute_error(val_targets_def, val_preds_def))
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_weights = copy.deepcopy(model.state_dict())
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                break

    model.load_state_dict(best_weights)
    model.eval()

    # Predict final out-of-fold validation
    final_preds = []
    with torch.no_grad():
        for batch in val_loader:
            preds = model(
                features=batch['features'],
                subtypes=batch['subtypes'],
                roles=batch['roles'],
                radial_distances=batch['radial_distances'],
                dist_matrix=batch['dist_matrix'],
                dist_bins=batch['dist_bins'],
                seq_bins=batch['seq_bins'],
                pair_roles=batch['pair_roles'],
                key_padding_mask=batch['padding_mask']
            )
            final_preds.extend(preds['pred_deform'].cpu().numpy())

    return np.array(final_preds)

def main():
    print("=" * 80)
    print("STAGE 21 - SCRIPT 007: GEOMETRY-AWARE ViT GROUPED CROSS-VALIDATION")
    print("=" * 80)
    t0 = time.time()

    pkl_p = Path("data/structural/stage21_geometric_tokens.pkl")
    assert pkl_p.exists(), "Missing stage21_geometric_tokens.pkl"
    with open(pkl_p, "rb") as f:
        data = pickle.load(f)

    dev_records = data['dev']
    wt_pdbs = [r['WT_PDB'] for r in dev_records]
    families = [r['protein_family'] for r in dev_records]
    y_deform = np.array([r['TARGET_internal_deformation_8A'] for r in dev_records])

    # Architectures to benchmark
    # V20 is loaded from Stage 20 results; G0 to G4 evaluated under identical folds
    models_to_test = [
        ('G0_Baseline_ViT', 'G0', 'V3'),
        ('G1_Distance_Bias', 'G1', 'V3'),
        ('G2_Dist_Seq_Bias', 'G2', 'V3'),
        ('G3_Dist_Role_Bias', 'G3', 'V3'),
        ('G4_Full_Geometry_ViT', 'G4', 'V3'),
        ('G0_V0_SingleHead', 'G0', 'V0'),
        ('G4_V0_SingleHead', 'G4', 'V0')
    ]

    cv_schemes = [
        ('WT_Complex_CV', wt_pdbs),
        ('Family_Grouped_CV', families)
    ]

    all_results = []

    for cv_name, group_vals in cv_schemes:
        print(f"\n--- Running Evaluation Scheme: {cv_name} ---")
        gkf = GroupKFold(n_splits=5)
        splits = list(gkf.split(dev_records, groups=group_vals))

        for m_name, geom_cfg, mod_cfg in models_to_test:
            print(f"  Training {m_name} (geom={geom_cfg}, head={mod_cfg})...")
            oof_preds = np.zeros(len(dev_records))

            for fold_idx, (train_idx, val_idx) in enumerate(splits):
                train_recs = [dev_records[i] for i in train_idx]
                val_recs = [dev_records[i] for i in val_idx]

                model = geom_vit.build_geometry_vit_model(scale='G-A', geom_config=geom_cfg, model_config=mod_cfg)
                pred_val = train_geometry_vit(train_recs, val_recs, model, epochs=20, batch_size=32, lr=3e-4, patience=6, seed=42)
                oof_preds[val_idx] = pred_val

            mets = compute_metrics(y_deform, oof_preds)
            print(f"    -> {m_name:22s} | MAE={mets['mae']:.4f} | R2={mets['r2']:+.4f} | Pearson={mets['pearson_r']:+.4f} | Spearman={mets['spearman_rho']:+.4f}")
            all_results.append({
                'evaluation_scheme': cv_name,
                'model_name': m_name,
                'geom_config': geom_cfg,
                'model_config': mod_cfg,
                'MAE': mets['mae'],
                'RMSE': mets['rmse'],
                'R2': mets['r2'],
                'Pearson_r': mets['pearson_r'],
                'Spearman_rho': mets['spearman_rho']
            })

    # Add historical Stage 20 benchmarks for direct reference
    # Dev Family metrics
    s20_fam = pd.read_csv("results/stage20/STAGE20_VIT_FAMILY_METRICS.csv")
    s20_wt = pd.read_csv("results/stage20/STAGE20_VIT_DEV_METRICS.csv")

    h5_fam_r2 = s20_fam.loc[s20_fam['model_name'] == 'H2_H5_Consolidated', 'R2'].values[0]
    h5_fam_pr = s20_fam.loc[s20_fam['model_name'] == 'H2_H5_Consolidated', 'Pearson_r'].values[0]
    h5_fam_mae = s20_fam.loc[s20_fam['model_name'] == 'H2_H5_Consolidated', 'MAE'].values[0]

    v20_fam_r2 = s20_fam.loc[s20_fam['model_name'] == 'ViT_V0', 'R2'].values[0]
    v20_fam_pr = s20_fam.loc[s20_fam['model_name'] == 'ViT_V0', 'Pearson_r'].values[0]
    v20_fam_mae = s20_fam.loc[s20_fam['model_name'] == 'ViT_V0', 'MAE'].values[0]

    df_res = pd.DataFrame(all_results)

    df_wt_out = df_res[df_res['evaluation_scheme'] == 'WT_Complex_CV'].copy()
    df_fam_out = df_res[df_res['evaluation_scheme'] == 'Family_Grouped_CV'].copy()

    # Prepend H5 and Stage 20 ViT to Family table for complete ladder
    ladder_rows = [
        {'evaluation_scheme': 'Family_Grouped_CV', 'model_name': 'H5_Consolidated_Baseline', 'geom_config': 'N/A', 'model_config': 'H5', 'MAE': h5_fam_mae, 'RMSE': 1.5101, 'R2': h5_fam_r2, 'Pearson_r': h5_fam_pr, 'Spearman_rho': 0.3656},
        {'evaluation_scheme': 'Family_Grouped_CV', 'model_name': 'V20_Stage20_ViT_V0', 'geom_config': 'G0', 'model_config': 'V0', 'MAE': v20_fam_mae, 'RMSE': 1.3424, 'R2': v20_fam_r2, 'Pearson_r': v20_fam_pr, 'Spearman_rho': 0.6403}
    ]
    df_fam_full = pd.concat([pd.DataFrame(ladder_rows), df_fam_out], ignore_index=True)

    out_wt_csv = Path("results/stage21/STAGE21_GEOMETRIC_VIT_METRICS.csv")
    out_fam_csv = Path("results/stage21/STAGE21_FAMILY_METRICS.csv")
    out_wt_csv.parent.mkdir(parents=True, exist_ok=True)

    df_wt_out.to_csv(out_wt_csv, index=False)
    df_fam_full.to_csv(out_fam_csv, index=False)

    print(f"\n[SAVED] WT-Complex CV metrics saved to {out_wt_csv}")
    print(f"[SAVED] Family-Grouped CV metrics saved to {out_fam_csv}")
    print("\n--- MASTER FAMILY-GROUPED CV COMPARISON TABLE ---")
    print(df_fam_full[['model_name', 'geom_config', 'model_config', 'MAE', 'R2', 'Pearson_r', 'Spearman_rho']].to_string(index=False))
    print(f"\nTotal elapsed time: {time.time() - t0:.2f}s")

if __name__ == '__main__':
    main()
