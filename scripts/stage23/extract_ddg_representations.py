"""
extract_ddg_representations.py
Helper for Stage 23: Precomputes and caches frozen structural representations and uncertainty
for the 175-mutation clean ΔΔG cohort.
"""

import sys
import pickle
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path("a:/project")
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "stage20"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "stage21"))

vit20_models = importlib.import_module("004_vit_models")
vit20_train = importlib.import_module("005_vit_training")
geom_models = importlib.import_module("006_geometry_vit_models")
geom_cv = importlib.import_module("007_grouped_cv")

def compute_mc(model, loader, is_geom=False, n_passes=5):
    model.train()
    all_passes = []
    with torch.no_grad():
        for _ in range(n_passes):
            pass_preds = []
            for b in loader:
                if is_geom:
                    preds = model(
                        features=b['features'], subtypes=b['subtypes'], roles=b['roles'],
                        radial_distances=b['radial_distances'], dist_matrix=b['dist_matrix'],
                        dist_bins=b['dist_bins'], seq_bins=b['seq_bins'], pair_roles=b['pair_roles'],
                        key_padding_mask=b['padding_mask']
                    )
                else:
                    preds = model(
                        features=b['features'], subtypes=b['subtypes'], roles=b['roles'],
                        distances=b['distances'], key_padding_mask=b['padding_mask']
                    )
                pass_preds.extend(preds['pred_deform'].cpu().numpy())
            all_passes.append(pass_preds)
    model.eval()
    arr = np.array(all_passes)
    return np.mean(arr, axis=0), np.std(arr, axis=0) + 1e-4

def main():
    print("=" * 80)
    print("EXTRACTING & CACHING STAGE 23 ΔΔG STRUCTURAL REPRESENTATIONS")
    print("=" * 80)

    cohort_p = PROJECT_ROOT / "data" / "structural" / "stage22_expanded_ddg_cohort.parquet"
    tokens_p = PROJECT_ROOT / "data" / "structural" / "stage22_expanded_ddg_tokens.pkl"
    df_cohort = pd.read_parquet(cohort_p)
    with open(tokens_p, "rb") as f:
        bundle = pickle.load(f)
    toks20 = bundle['tokens20']
    toks21 = bundle['tokens21']

    # Dev tokens
    with open(PROJECT_ROOT / "data" / "structural" / "stage20_structural_tokens.pkl", "rb") as f:
        data20_dev = pickle.load(f)['dev']
    with open(PROJECT_ROOT / "data" / "structural" / "stage21_geometric_tokens.pkl", "rb") as f:
        data21_dev = pickle.load(f)['dev']

    # 1. Train Model V0 (Small-A, P2)
    torch.manual_seed(42)
    np.random.seed(42)
    m20 = vit20_models.build_vit_model(scale='Small-A', pos_type='P2', model_config='V3')
    vit20_train.train_vit_pipeline(
        train_records=data20_dev, val_records=data20_dev[:30],
        model=m20, model_config='V3', radius=8.0, epochs=15, batch_size=32, lr=3e-4, weight_decay=1e-4, patience=5, seed=42
    )

    cohort_pids = df_cohort['pair_id'].tolist()
    ds20_cohort = vit20_train.StructuralTokenDataset([toks20[p] for p in cohort_pids], radius=8.0)
    loader20_cohort = torch.utils.data.DataLoader(ds20_cohort, batch_size=32, shuffle=False, collate_fn=vit20_train.collate_token_batch)
    eval20 = vit20_train.evaluate_model(m20, loader20_cohort, model_config='V3')
    v0_mean, v0_sig = compute_mc(m20, loader20_cohort, is_geom=False, n_passes=5)

    # 2. Train Model G4 (Geometry-ViT Small-A, G4)
    m21 = geom_models.build_geometry_vit_model(scale='G-A', geom_config='G4', model_config='V3')
    train_ds21 = geom_cv.GeometricTokenDataset(data21_dev, radius=8.0)
    val_ds21 = geom_cv.GeometricTokenDataset(data21_dev[:30], radius=8.0)
    train_loader21 = torch.utils.data.DataLoader(train_ds21, batch_size=32, shuffle=True, collate_fn=geom_cv.collate_geometric_batch)
    val_loader21 = torch.utils.data.DataLoader(val_ds21, batch_size=32, shuffle=False, collate_fn=geom_cv.collate_geometric_batch)

    opt21 = torch.optim.AdamW(m21.parameters(), lr=3e-4, weight_decay=1e-4)
    best_loss = float('inf')
    best_state21 = None

    for ep in range(15):
        m21.train()
        for b in train_loader21:
            opt21.zero_grad()
            preds = m21(
                features=b['features'], subtypes=b['subtypes'], roles=b['roles'],
                radial_distances=b['radial_distances'], dist_matrix=b['dist_matrix'],
                dist_bins=b['dist_bins'], seq_bins=b['seq_bins'], pair_roles=b['pair_roles'],
                key_padding_mask=b['padding_mask']
            )
            l_def = F.smooth_l1_loss(preds['pred_deform'], b['target_deform'])
            l_ca = F.smooth_l1_loss(preds['pred_ca'], b['target_ca'])
            l_cls = (F.binary_cross_entropy_with_logits(preds['logits_loss'], b['target_loss']) +
                     F.binary_cross_entropy_with_logits(preds['logits_gain'], b['target_gain']))
            loss = l_def + 0.5 * l_ca + 0.2 * l_cls
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m21.parameters(), 1.0)
            opt21.step()

        m21.eval()
        val_losses = []
        with torch.no_grad():
            for b in val_loader21:
                preds = m21(
                    features=b['features'], subtypes=b['subtypes'], roles=b['roles'],
                    radial_distances=b['radial_distances'], dist_matrix=b['dist_matrix'],
                    dist_bins=b['dist_bins'], seq_bins=b['seq_bins'], pair_roles=b['pair_roles'],
                    key_padding_mask=b['padding_mask']
                )
                val_losses.append(F.smooth_l1_loss(preds['pred_deform'], b['target_deform']).item())
        mean_val = float(np.mean(val_losses))
        if mean_val < best_loss:
            best_loss = mean_val
            best_state21 = {k: v.cpu().clone() for k, v in m21.state_dict().items()}

    m21.load_state_dict(best_state21)
    m21.eval()

    ds21_cohort = geom_cv.GeometricTokenDataset([toks21[p] for p in cohort_pids], radius=8.0)
    loader21_cohort = torch.utils.data.DataLoader(ds21_cohort, batch_size=32, shuffle=False, collate_fn=geom_cv.collate_geometric_batch)

    preds_g4_def, preds_g4_ca, probs_g4_loss, probs_g4_gain = [], [], [], []
    with torch.no_grad():
        for b in loader21_cohort:
            preds = m21(
                features=b['features'], subtypes=b['subtypes'], roles=b['roles'],
                radial_distances=b['radial_distances'], dist_matrix=b['dist_matrix'],
                dist_bins=b['dist_bins'], seq_bins=b['seq_bins'], pair_roles=b['pair_roles'],
                key_padding_mask=b['padding_mask']
            )
            preds_g4_def.extend(preds['pred_deform'].cpu().numpy())
            preds_g4_ca.extend(preds['pred_ca'].cpu().numpy())
            probs_g4_loss.extend(preds['prob_loss'].cpu().numpy())
            probs_g4_gain.extend(preds['prob_gain'].cpu().numpy())

    g4_mean, g4_sig = compute_mc(m21, loader21_cohort, is_geom=True, n_passes=5)

    # 3. Model R3 Ensemble representations
    r3_pred_def = 0.5 * eval20['pred_deform'] + 0.5 * np.array(preds_g4_def)
    r3_pred_ca = 0.5 * eval20['pred_ca'] + 0.5 * np.array(preds_g4_ca)
    r3_prob_loss = 0.5 * eval20['prob_loss'] + 0.5 * np.array(probs_g4_loss)
    r3_prob_gain = 0.5 * eval20['prob_gain'] + 0.5 * np.array(probs_g4_gain)
    r3_sig = np.sqrt(0.5**2 * v0_sig**2 + 0.5**2 * g4_sig**2)

    # Assign to dataframe
    df_out = df_cohort.copy()
    df_out['v0_pred_deform'] = eval20['pred_deform']
    df_out['v0_pred_ca'] = eval20['pred_ca']
    df_out['v0_prob_loss'] = eval20['prob_loss']
    df_out['v0_prob_gain'] = eval20['prob_gain']
    df_out['v0_sigma'] = v0_sig

    df_out['g4_pred_deform'] = np.array(preds_g4_def)
    df_out['g4_pred_ca'] = np.array(preds_g4_ca)
    df_out['g4_prob_loss'] = np.array(probs_g4_loss)
    df_out['g4_prob_gain'] = np.array(probs_g4_gain)
    df_out['g4_sigma'] = g4_sig

    df_out['r3_pred_deform'] = r3_pred_def
    df_out['r3_pred_ca'] = r3_pred_ca
    df_out['r3_prob_loss'] = r3_prob_loss
    df_out['r3_prob_gain'] = r3_prob_gain
    df_out['r3_sigma'] = r3_sig

    # Add protein_family from stage19_expanded_safe_pairs
    df_fam = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "stage19_expanded_safe_pairs.parquet")
    pdb2fam = dict(zip(df_fam['WT_PDB'], df_fam['protein_family']))
    df_out['protein_family'] = df_out['WT_PDB'].map(pdb2fam).fillna(df_out['WT_PDB'])

    out_p = PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet"
    df_out.to_parquet(out_p)
    print(f"[SAVED] Precomputed representations to {out_p}")

if __name__ == "__main__":
    main()
