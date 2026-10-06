"""
003_oof_specialist_predictions.py
Stage 22 Script 003: Generate Strict Out-of-Fold Specialist Predictions & Uncertainty

Section 6 & Section 15 Requirements:
- Strictly out-of-fold predictions: never train router on in-sample predictions
- Generate OOF predictions and uncertainty estimates (sigma_V0, sigma_G4, sigma_H5) for:
  1. 5-Fold Family-Grouped Cross-Validation (Primary Scheme)
  2. 5-Fold WT-Complex Held-Out Cross-Validation (Secondary Scheme)
- Specialists:
  * Specialist V0: Structure-ViT Small-A (P2 radial encoding)
  * Specialist G4: GeometryAwareViT Small-A (G4 relative bias)
  * Specialist H5: HistGradientBoosting interface model (76 features)
- Outputs:
  * data/structural/stage22_specialist_oof_predictions.parquet
"""

import sys
import json
import pickle
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path("a:/project")
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "stage20"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "stage21"))

vit20_models = importlib.import_module("004_vit_models")
vit20_train = importlib.import_module("005_vit_training")
geom_models = importlib.import_module("006_geometry_vit_models")
geom_cv = importlib.import_module("007_grouped_cv")

OUT_PARQUET = PROJECT_ROOT / "data" / "structural" / "stage22_specialist_oof_predictions.parquet"

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def compute_mc_uncertainty(model, loader, is_geom=False, n_passes=5):
    """Compute Monte Carlo dropout predictive mean and standard deviation."""
    model.train()  # Keep dropout active
    all_passes = []
    with torch.no_grad():
        for _ in range(n_passes):
            pass_preds = []
            for batch in loader:
                if is_geom:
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
                else:
                    preds = model(
                        features=batch['features'],
                        subtypes=batch['subtypes'],
                        roles=batch['roles'],
                        distances=batch['distances'],
                        key_padding_mask=batch['padding_mask']
                    )
                pass_preds.extend(preds['pred_deform'].cpu().numpy())
            all_passes.append(pass_preds)
    model.eval()
    arr = np.array(all_passes)  # shape (n_passes, N)
    pred_mean = np.mean(arr, axis=0)
    pred_std = np.std(arr, axis=0) + 1e-4
    return pred_mean, pred_std

def main():
    print("=" * 80)
    print("STAGE 22 - SCRIPT 003: STRICT OUT-OF-FOLD SPECIALIST PREDICTIONS")
    print("=" * 80)
    set_seed(42)

    # 1. Load Data
    dev_parquet = PROJECT_ROOT / "data" / "structural" / "stage19_expanded_safe_pairs.parquet"
    tokens20_p = PROJECT_ROOT / "data" / "structural" / "stage20_structural_tokens.pkl"
    tokens21_p = PROJECT_ROOT / "data" / "structural" / "stage21_geometric_tokens.pkl"
    spec_json = PROJECT_ROOT / "results" / "stage20" / "STAGE20_H5_FROZEN_SPEC.json"

    df_dev = pd.read_parquet(dev_parquet)
    with open(tokens20_p, "rb") as f:
        tok20_data = pickle.load(f)
    with open(tokens21_p, "rb") as f:
        tok21_data = pickle.load(f)
    with open(spec_json, "r") as f:
        spec = json.load(f)

    dev_recs20 = tok20_data['dev']
    dev_recs21 = tok21_data['dev']
    y_true = df_dev['TARGET_internal_deformation_8A'].values
    N = len(df_dev)

    # H5 Features
    feat_cols = [c for c in spec['feature_specification']['interface_features'] if c in df_dev.columns]
    X_h5 = df_dev[feat_cols].copy().fillna(0.0).values

    out_df = pd.DataFrame(index=df_dev.index)
    out_df['pair_id'] = df_dev['pair_id']
    out_df['WT_PDB'] = df_dev['WT_PDB']
    out_df['protein_family'] = df_dev['protein_family']
    out_df['target_deformation'] = y_true

    # -------------------------------------------------------------
    # SCHEME A: 5-Fold Family-Grouped Cross-Validation (PRIMARY)
    # -------------------------------------------------------------
    print("\n--- Scheme A: 5-Fold Family-Grouped Cross-Validation ---")
    gkf_fam = GroupKFold(n_splits=5)
    splits_fam = list(gkf_fam.split(df_dev, groups=df_dev['protein_family']))

    oof_fam_v0 = np.zeros(N)
    oof_fam_g4 = np.zeros(N)
    oof_fam_h5 = np.zeros(N)
    sigma_fam_v0 = np.zeros(N)
    sigma_fam_g4 = np.zeros(N)
    sigma_fam_h5 = np.zeros(N)

    # Secondary target predictions for G4
    oof_fam_g4_ca = np.zeros(N)
    oof_fam_g4_loss = np.zeros(N)
    oof_fam_g4_gain = np.zeros(N)

    for fold, (tr, te) in enumerate(splits_fam):
        print(f"  [Family Fold {fold+1}/5] Train N={len(tr)}, Val N={len(te)}...")
        
        # 1. Specialist H5
        m_h5 = HistGradientBoostingRegressor(loss='absolute_error', max_iter=100, max_depth=4, l2_regularization=1.0, random_state=42 + fold)
        m_h5.fit(X_h5[tr], y_true[tr])
        h5_val = m_h5.predict(X_h5[te])
        oof_fam_h5[te] = h5_val
        # Residual variance based uncertainty proxy on training fold
        h5_train_res = np.abs(y_true[tr] - m_h5.predict(X_h5[tr]))
        sigma_fam_h5[te] = np.mean(h5_train_res)

        # 2. Specialist V0
        m20 = vit20_models.build_vit_model(scale='Small-A', pos_type='P2', model_config='V0')
        tr_recs20 = [dev_recs20[i] for i in tr]
        te_recs20 = [dev_recs20[i] for i in te]
        ds_te20 = vit20_train.StructuralTokenDataset(te_recs20, radius=8.0)
        loader_te20 = torch.utils.data.DataLoader(ds_te20, batch_size=32, shuffle=False, collate_fn=vit20_train.collate_token_batch)

        vit20_train.train_vit_pipeline(
            train_records=tr_recs20,
            val_records=te_recs20,
            model=m20,
            model_config='V0',
            radius=8.0,
            epochs=15,
            batch_size=32,
            lr=3e-4,
            weight_decay=1e-4,
            patience=5,
            seed=42 + fold
        )
        mean_v0, std_v0 = compute_mc_uncertainty(m20, loader_te20, is_geom=False, n_passes=5)
        oof_fam_v0[te] = mean_v0
        sigma_fam_v0[te] = std_v0

        # 3. Specialist G4
        m21 = geom_models.build_geometry_vit_model(scale='G-A', geom_config='G4', model_config='V3')
        tr_recs21 = [dev_recs21[i] for i in tr]
        te_recs21 = [dev_recs21[i] for i in te]

        tr_ds21 = geom_cv.GeometricTokenDataset(tr_recs21, radius=8.0)
        te_ds21 = geom_cv.GeometricTokenDataset(te_recs21, radius=8.0)
        tr_loader21 = torch.utils.data.DataLoader(tr_ds21, batch_size=32, shuffle=True, collate_fn=geom_cv.collate_geometric_batch)
        te_loader21 = torch.utils.data.DataLoader(te_ds21, batch_size=32, shuffle=False, collate_fn=geom_cv.collate_geometric_batch)

        optimizer = torch.optim.AdamW(m21.parameters(), lr=3e-4, weight_decay=1e-4)
        for ep in range(15):
            m21.train()
            for b in tr_loader21:
                optimizer.zero_grad()
                preds = m21(
                    features=b['features'],
                    subtypes=b['subtypes'],
                    roles=b['roles'],
                    radial_distances=b['radial_distances'],
                    dist_matrix=b['dist_matrix'],
                    dist_bins=b['dist_bins'],
                    seq_bins=b['seq_bins'],
                    pair_roles=b['pair_roles'],
                    key_padding_mask=b['padding_mask']
                )
                l = F.smooth_l1_loss(preds['pred_deform'], b['target_deform']) + 0.5 * F.smooth_l1_loss(preds['pred_ca'], b['target_ca'])
                l.backward()
                torch.nn.utils.clip_grad_norm_(m21.parameters(), 1.0)
                optimizer.step()

        mean_g4, std_g4 = compute_mc_uncertainty(m21, te_loader21, is_geom=True, n_passes=5)
        oof_fam_g4[te] = mean_g4
        sigma_fam_g4[te] = std_g4

        # Secondary predictions
        m21.eval()
        with torch.no_grad():
            ca_preds, loss_preds, gain_preds = [], [], []
            for b in te_loader21:
                p = m21(
                    features=b['features'],
                    subtypes=b['subtypes'],
                    roles=b['roles'],
                    radial_distances=b['radial_distances'],
                    dist_matrix=b['dist_matrix'],
                    dist_bins=b['dist_bins'],
                    seq_bins=b['seq_bins'],
                    pair_roles=b['pair_roles'],
                    key_padding_mask=b['padding_mask']
                )
                ca_preds.extend(p['pred_ca'].cpu().numpy())
                loss_preds.extend(p['prob_loss'].cpu().numpy())
                gain_preds.extend(p['prob_gain'].cpu().numpy())
            oof_fam_g4_ca[te] = ca_preds
            oof_fam_g4_loss[te] = loss_preds
            oof_fam_g4_gain[te] = gain_preds

    out_df['oof_fam_v0'] = oof_fam_v0
    out_df['oof_fam_g4'] = oof_fam_g4
    out_df['oof_fam_h5'] = oof_fam_h5
    out_df['sigma_fam_v0'] = sigma_fam_v0
    out_df['sigma_fam_g4'] = sigma_fam_g4
    out_df['sigma_fam_h5'] = sigma_fam_h5

    out_df['oof_fam_g4_ca'] = oof_fam_g4_ca
    out_df['oof_fam_g4_loss'] = oof_fam_g4_loss
    out_df['oof_fam_g4_gain'] = oof_fam_g4_gain

    # -------------------------------------------------------------
    # SCHEME B: 5-Fold WT-Complex Held-Out Cross-Validation (SECONDARY)
    # -------------------------------------------------------------
    print("\n--- Scheme B: 5-Fold WT-Complex Held-Out Cross-Validation ---")
    gkf_c = GroupKFold(n_splits=5)
    splits_c = list(gkf_c.split(df_dev, groups=df_dev['WT_PDB']))

    oof_wt_v0 = np.zeros(N)
    oof_wt_g4 = np.zeros(N)
    oof_wt_h5 = np.zeros(N)
    sigma_wt_v0 = np.zeros(N)
    sigma_wt_g4 = np.zeros(N)
    sigma_wt_h5 = np.zeros(N)

    for fold, (tr, te) in enumerate(splits_c):
        print(f"  [WT-Complex Fold {fold+1}/5] Train N={len(tr)}, Val N={len(te)}...")
        
        # 1. H5
        m_h5 = HistGradientBoostingRegressor(loss='absolute_error', max_iter=100, max_depth=4, l2_regularization=1.0, random_state=42 + fold)
        m_h5.fit(X_h5[tr], y_true[tr])
        oof_wt_h5[te] = m_h5.predict(X_h5[te])
        sigma_wt_h5[te] = np.mean(np.abs(y_true[tr] - m_h5.predict(X_h5[tr])))

        # 2. V0
        m20 = vit20_models.build_vit_model(scale='Small-A', pos_type='P2', model_config='V0')
        tr_recs20 = [dev_recs20[i] for i in tr]
        te_recs20 = [dev_recs20[i] for i in te]
        ds_te20 = vit20_train.StructuralTokenDataset(te_recs20, radius=8.0)
        loader_te20 = torch.utils.data.DataLoader(ds_te20, batch_size=32, shuffle=False, collate_fn=vit20_train.collate_token_batch)

        vit20_train.train_vit_pipeline(
            train_records=tr_recs20,
            val_records=te_recs20,
            model=m20,
            model_config='V0',
            radius=8.0,
            epochs=15,
            batch_size=32,
            lr=3e-4,
            weight_decay=1e-4,
            patience=5,
            seed=42 + fold
        )
        mean_v0, std_v0 = compute_mc_uncertainty(m20, loader_te20, is_geom=False, n_passes=5)
        oof_wt_v0[te] = mean_v0
        sigma_wt_v0[te] = std_v0

        # 3. G4
        m21 = geom_models.build_geometry_vit_model(scale='G-A', geom_config='G4', model_config='V3')
        tr_recs21 = [dev_recs21[i] for i in tr]
        te_recs21 = [dev_recs21[i] for i in te]

        tr_ds21 = geom_cv.GeometricTokenDataset(tr_recs21, radius=8.0)
        te_ds21 = geom_cv.GeometricTokenDataset(te_recs21, radius=8.0)
        tr_loader21 = torch.utils.data.DataLoader(tr_ds21, batch_size=32, shuffle=True, collate_fn=geom_cv.collate_geometric_batch)
        te_loader21 = torch.utils.data.DataLoader(te_ds21, batch_size=32, shuffle=False, collate_fn=geom_cv.collate_geometric_batch)

        optimizer = torch.optim.AdamW(m21.parameters(), lr=3e-4, weight_decay=1e-4)
        for ep in range(15):
            m21.train()
            for b in tr_loader21:
                optimizer.zero_grad()
                preds = m21(
                    features=b['features'],
                    subtypes=b['subtypes'],
                    roles=b['roles'],
                    radial_distances=b['radial_distances'],
                    dist_matrix=b['dist_matrix'],
                    dist_bins=b['dist_bins'],
                    seq_bins=b['seq_bins'],
                    pair_roles=b['pair_roles'],
                    key_padding_mask=b['padding_mask']
                )
                l = F.smooth_l1_loss(preds['pred_deform'], b['target_deform']) + 0.5 * F.smooth_l1_loss(preds['pred_ca'], b['target_ca'])
                l.backward()
                torch.nn.utils.clip_grad_norm_(m21.parameters(), 1.0)
                optimizer.step()

        mean_g4, std_g4 = compute_mc_uncertainty(m21, te_loader21, is_geom=True, n_passes=5)
        oof_wt_g4[te] = mean_g4
        sigma_wt_g4[te] = std_g4

    out_df['oof_wt_v0'] = oof_wt_v0
    out_df['oof_wt_g4'] = oof_wt_g4
    out_df['oof_wt_h5'] = oof_wt_h5
    out_df['sigma_wt_v0'] = sigma_wt_v0
    out_df['sigma_wt_g4'] = sigma_wt_g4
    out_df['sigma_wt_h5'] = sigma_wt_h5

    # Save to parquet
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(OUT_PARQUET, index=False)
    print(f"\n[SAVED] Saved all OOF specialist predictions and uncertainties to {OUT_PARQUET}")

if __name__ == '__main__':
    main()
