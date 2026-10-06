"""
017_failure_analysis.py
Stage 21 Script 017: Comprehensive Failure Analysis and Biophysical Stratification

Section 28 Requirements:
Classify errors by:
- mutation class (Aromatic, Charged, Polar, Hydrophobic, Gly/Pro)
- Delta charge (neutral vs altered)
- Delta volume (small <=30 A3 vs large >30 A3)
- interface distance (direct <=4.5A vs distal >4.5A)
- interface size / density (low density vs high density)
- quality tier (GOLD, SILVER, BRONZE)
- protein family (Polymerase, Family 0, Family 1, etc.)
- secondary structure / burial (Buried vs Exposed, Rigid vs Flexible)
- DNA context (Major groove width wide vs narrow, Direct base contact vs non-contact)

Compare:
H5 vs Stage 20 ViT vs Stage 21 Geometry ViT (G4)

Outputs:
- results/stage21/STAGE21_FAILURE_ANALYSIS.csv
"""

import sys
import json
import pickle
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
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

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    print("=" * 80)
    print("STAGE 21 - SCRIPT 017: BIOPHYSICAL FAILURE ANALYSIS (H5 vs ViT20 vs ViT-G4)")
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

    # H5 Features
    feat_cols = [c for c in spec['feature_specification']['interface_features'] if c in df_dev.columns]
    X_h5 = df_dev[feat_cols].copy().fillna(0.0).values

    # 5-Fold Cross-Validation for Out-Of-Fold Predictions
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(kf.split(df_dev))

    oof_h5 = np.zeros(len(df_dev))
    oof_vit20 = np.zeros(len(df_dev))
    oof_geom21 = np.zeros(len(df_dev))

    print("\n[1/3] Computing H5 OOF predictions...")
    for tr, te in splits:
        m_h5 = HistGradientBoostingRegressor(loss='absolute_error', max_iter=100, max_depth=4, l2_regularization=1.0, random_state=42)
        m_h5.fit(X_h5[tr], y_true[tr])
        oof_h5[te] = m_h5.predict(X_h5[te])

    print("[2/3] Computing Stage 20 ViT OOF predictions...")
    for fold, (tr, te) in enumerate(splits):
        m20 = vit20_models.build_vit_model(scale='Small-A', pos_type='P2', model_config='V3')
        tr_recs = [dev_recs20[i] for i in tr]
        te_recs = [dev_recs20[i] for i in te]
        res = vit20_train.train_vit_pipeline(
            train_records=tr_recs,
            val_records=te_recs,
            model=m20,
            model_config='V3',
            radius=8.0,
            epochs=15,
            batch_size=32,
            lr=3e-4,
            weight_decay=1e-4,
            patience=5,
            seed=42 + fold
        )
        oof_vit20[te] = res['predictions']['pred_deform']

    print("[3/3] Computing Stage 21 Geometry ViT (G4) OOF predictions...")
    for fold, (tr, te) in enumerate(splits):
        m21 = geom_models.build_geometry_vit_model(scale='G-A', geom_config='G4', model_config='V3')
        tr_recs = [dev_recs21[i] for i in tr]
        te_recs = [dev_recs21[i] for i in te]

        tr_ds = geom_cv.GeometricTokenDataset(tr_recs, radius=8.0)
        te_ds = geom_cv.GeometricTokenDataset(te_recs, radius=8.0)
        tr_loader = torch.utils.data.DataLoader(tr_ds, batch_size=32, shuffle=True, collate_fn=geom_cv.collate_geometric_batch)
        te_loader = torch.utils.data.DataLoader(te_ds, batch_size=32, shuffle=False, collate_fn=geom_cv.collate_geometric_batch)

        optimizer = torch.optim.AdamW(m21.parameters(), lr=3e-4, weight_decay=1e-4)
        best_mae = float('inf')
        best_preds = None

        for ep in range(15):
            m21.train()
            for b in tr_loader:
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
                l = F.smooth_l1_loss(preds['pred_deform'], b['target_deform'])
                l.backward()
                torch.nn.utils.clip_grad_norm_(m21.parameters(), 1.0)
                optimizer.step()

            # Val
            m21.eval()
            fold_preds = []
            fold_targets = []
            with torch.no_grad():
                for b in te_loader:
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
                    fold_preds.extend(p['pred_deform'].cpu().numpy())
                    fold_targets.extend(b['target_deform'].cpu().numpy())

            val_mae = float(mean_absolute_error(fold_targets, fold_preds))
            if val_mae < best_mae:
                best_mae = val_mae
                best_preds = np.array(fold_preds)

        oof_geom21[te] = best_preds

    df_dev['oof_h5'] = oof_h5
    df_dev['oof_vit20'] = oof_vit20
    df_dev['oof_geom21'] = oof_geom21

    # Define Strata across all 9 required biophysical categories
    categories = []

    # 1. Delta Charge
    categories.append(('Charge_Neutral (|dq|=0)', 'Delta_Charge', df_dev['INPUT_MUT_delta_charge'].abs() == 0))
    categories.append(('Charge_Altered (|dq|>0)', 'Delta_Charge', df_dev['INPUT_MUT_delta_charge'].abs() > 0))

    # 2. Delta Volume
    categories.append(('Small_Volume_Delta (|dV|<=30A3)', 'Delta_Volume', df_dev['INPUT_MUT_delta_vol'].abs() <= 30.0))
    categories.append(('Large_Volume_Delta (|dV|>30A3)', 'Delta_Volume', df_dev['INPUT_MUT_delta_vol'].abs() > 30.0))

    # 3. Interface Distance
    categories.append(('Direct_DNA_Contact (dist<=4.5A)', 'Interface_Distance', df_dev['INPUT_wt_dna_min_dist'] <= 4.5))
    categories.append(('Proximal_Residue (4.5A<dist<=8.0A)', 'Interface_Distance', (df_dev['INPUT_wt_dna_min_dist'] > 4.5) & (df_dev['INPUT_wt_dna_min_dist'] <= 8.0)))
    categories.append(('Distal_Residue (dist>8.0A)', 'Interface_Distance', df_dev['INPUT_wt_dna_min_dist'] > 8.0))

    # 4. Mutation Chemistry Class
    # Derive from WT amino acid in records
    wt_aas = [r['wt_aa'] for r in dev_recs21]
    mut_aas = [r['mut_aa'] for r in dev_recs21]
    df_dev['wt_aa'] = wt_aas
    df_dev['mut_aa'] = mut_aas

    hydrophobic = {'A', 'V', 'L', 'I', 'M', 'P', 'F', 'W'}
    polar = {'S', 'T', 'N', 'Q', 'C', 'Y'}
    charged = {'K', 'R', 'H', 'D', 'E'}
    aromatic = {'F', 'Y', 'W', 'H'}

    categories.append(('MutClass_Hydrophobic_WT', 'Mutation_Class', df_dev['wt_aa'].isin(hydrophobic)))
    categories.append(('MutClass_Polar_WT', 'Mutation_Class', df_dev['wt_aa'].isin(polar)))
    categories.append(('MutClass_Charged_WT', 'Mutation_Class', df_dev['wt_aa'].isin(charged)))
    categories.append(('MutClass_Aromatic_WT', 'Mutation_Class', df_dev['wt_aa'].isin(aromatic)))
    categories.append(('MutClass_Gly_Pro_Perturbation', 'Mutation_Class', df_dev['wt_aa'].isin({'G', 'P'}) | df_dev['mut_aa'].isin({'G', 'P'})))

    # 5. Interface Size / Density
    med_dens = df_dev['INPUT_SCALE_B_interface_contact_density'].median()
    categories.append(('Low_Contact_Density (<median)', 'Interface_Density', df_dev['INPUT_SCALE_B_interface_contact_density'] < med_dens))
    categories.append(('High_Contact_Density (>=median)', 'Interface_Density', df_dev['INPUT_SCALE_B_interface_contact_density'] >= med_dens))

    # 6. Quality Tier
    for q in sorted(df_dev['quality_tier'].unique()):
        categories.append((f'Quality_Tier_{q}', 'Quality_Tier', df_dev['quality_tier'] == q))

    # 7. Protein Family
    top_fams = df_dev['protein_family'].value_counts().head(3).index
    for fam in top_fams:
        categories.append((f'Family_{fam}', 'Protein_Family', df_dev['protein_family'] == fam))

    # 8. Secondary Structure / Burial
    categories.append(('Buried_Core (depth>=3.0A)', 'Secondary_Structure', df_dev['INPUT_wt_residue_depth'] >= 3.0))
    categories.append(('Surface_Exposed (depth<3.0A)', 'Secondary_Structure', df_dev['INPUT_wt_residue_depth'] < 3.0))

    # 9. DNA Context
    med_groove = df_dev['INPUT_WT_major_groove_width'].median()
    categories.append(('Major_Groove_Wide (>=median)', 'DNA_Context', df_dev['INPUT_WT_major_groove_width'] >= med_groove))
    categories.append(('Major_Groove_Narrow (<median)', 'DNA_Context', df_dev['INPUT_WT_major_groove_width'] < med_groove))

    # Compile Table
    rows = []
    print("\n--- Failure Mode Stratification Summary (H5 vs ViT20 vs GeometryViT21) ---")
    for name, cat_type, mask in categories:
        n = int(mask.sum())
        if n < 5: continue
        sub = df_dev[mask]
        m_h5 = float(mean_absolute_error(sub['TARGET_internal_deformation_8A'], sub['oof_h5']))
        m_v20 = float(mean_absolute_error(sub['TARGET_internal_deformation_8A'], sub['oof_vit20']))
        m_g21 = float(mean_absolute_error(sub['TARGET_internal_deformation_8A'], sub['oof_geom21']))

        delta_g_v20 = m_g21 - m_v20
        delta_g_h5 = m_g21 - m_h5

        models_mae = {'H5': m_h5, 'ViT20': m_v20, 'GeometryViT21': m_g21}
        best = min(models_mae, key=models_mae.get)

        r = {
            'stratum_name': name,
            'category_type': cat_type,
            'sample_count': n,
            'H5_MAE': round(m_h5, 4),
            'ViT20_MAE': round(m_v20, 4),
            'GeometryViT21_MAE': round(m_g21, 4),
            'Delta_MAE_G21_minus_ViT20': round(delta_g_v20, 4),
            'Delta_MAE_G21_minus_H5': round(delta_g_h5, 4),
            'best_model': best
        }
        rows.append(r)
        print(f"  {name:38s} | N={n:3d} | H5={m_h5:.4f} | ViT20={m_v20:.4f} | G21={m_g21:.4f} | Winner: {best}")

    df_out = pd.DataFrame(rows)
    out_csv = PROJECT_ROOT / "results" / "stage21" / "STAGE21_FAILURE_ANALYSIS.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Failure analysis saved to {out_csv}")

if __name__ == '__main__':
    main()
