"""
009_token_ablation.py
Stage 21 Script 009: Systematic Component & Geometry Ablation under Family-Grouped CV

Ablates components from the Geometry-Aware ViT (G4 architecture):
1. Full_Canonical_G4: All tokens, features, and relative geometric biases
2. No_Mutation_Chemistry: Mutation physicochemical deltas zeroed out
3. No_Radial_Distance: Token radial distance features and P2 radial embedding zeroed out
4. No_Pairwise_Distance_Bias: Pairwise distance bias module disabled (G4 -> G2)
5. No_Interface_Roles: Interface role embeddings and pairwise role biases disabled
6. No_Packing_Features: Local residue packing density features zeroed out
7. No_DNA_Tokens: All DNA nucleotide tokens dropped from sequence
8. No_Mutation_Token: Mutation token [MUT] zeroed out

Evaluated under 5-Fold Family-Grouped Cross-Validation.

Outputs:
- results/stage21/STAGE21_TOKEN_ABLATION.csv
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

sys.path.insert(0, str(Path(__file__).parent))
import importlib
geom_cv = importlib.import_module("007_grouped_cv")
geom_vit = importlib.import_module("006_geometry_vit_models")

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

def apply_ablation(records, ablation_type, radius=8.0):
    ablated_recs = []
    for r in records:
        r_copy = dict(r)
        tok = copy.deepcopy(r['tokens_by_radius'][radius])
        geom = copy.deepcopy(r['geom_by_radius'][radius])

        feats = tok['features']
        roles = tok['roles']
        subtypes = tok['subtypes']
        coords = tok['coords']

        dist_mat = geom['dist_matrix']
        dist_bins = geom['dist_bins']
        seq_bins = geom['seq_bins']
        pair_roles = geom['pair_roles']
        radial_dist = geom['radial_dist']

        if ablation_type == 'Full_Canonical_G4':
            pass
        elif ablation_type == 'No_Mutation_Chemistry':
            feats[1, :] = 0.0
        elif ablation_type == 'No_Radial_Distance':
            radial_dist[:] = 0.0
            feats[:, 0] = 0.0
        elif ablation_type == 'No_Pairwise_Distance_Bias':
            dist_mat[:] = 20.0
            dist_bins[:] = 4
        elif ablation_type == 'No_Interface_Roles':
            pair_roles[:] = 0
            roles[roles == 3] = 2
            roles[roles == 5] = 4
        elif ablation_type == 'No_Packing_Features':
            feats[:, 2:4] = 0.0
        elif ablation_type == 'No_DNA_Tokens':
            keep = (roles != 4) & (roles != 5)
            feats = feats[keep]
            roles = roles[keep]
            subtypes = subtypes[keep]
            coords = coords[keep]
            dist_mat = dist_mat[keep][:, keep]
            dist_bins = dist_bins[keep][:, keep]
            seq_bins = seq_bins[keep][:, keep]
            pair_roles = pair_roles[keep][:, keep]
            radial_dist = radial_dist[keep]
        elif ablation_type == 'No_Mutation_Token':
            feats[1, :] = 0.0
            roles[1] = 0
            subtypes[1] = 0

        tok['seq_len'] = len(roles)
        tok['features'] = feats
        tok['roles'] = roles
        tok['subtypes'] = subtypes
        tok['coords'] = coords

        geom['dist_matrix'] = dist_mat
        geom['dist_bins'] = dist_bins
        geom['seq_bins'] = seq_bins
        geom['pair_roles'] = pair_roles
        geom['radial_dist'] = radial_dist

        r_copy['tokens_by_radius'] = {radius: tok}
        r_copy['geom_by_radius'] = {radius: geom}
        ablated_recs.append(r_copy)
    return ablated_recs

def main():
    print("=" * 80)
    print("STAGE 21 - SCRIPT 009: GEOMETRIC TOKEN & COMPONENT ABLATION")
    print("=" * 80)
    t0 = time.time()

    pkl_p = Path("data/structural/stage21_geometric_tokens.pkl")
    with open(pkl_p, "rb") as f:
        data = pickle.load(f)

    dev_records = data['dev']
    families = [r['protein_family'] for r in dev_records]
    y_deform = np.array([r['TARGET_internal_deformation_8A'] for r in dev_records])

    ablations = [
        'Full_Canonical_G4',
        'No_Mutation_Chemistry',
        'No_Radial_Distance',
        'No_Pairwise_Distance_Bias',
        'No_Interface_Roles',
        'No_Packing_Features',
        'No_DNA_Tokens',
        'No_Mutation_Token'
    ]

    ablation_results = []

    for abl in ablations:
        print(f"\nEvaluating Ablation: {abl}...")
        abl_recs = apply_ablation(dev_records, abl)

        gkf = GroupKFold(n_splits=5)
        splits = list(gkf.split(abl_recs, groups=families))
        oof_preds = np.zeros(len(dev_records))

        for tr, val in splits:
            tr_recs = [abl_recs[i] for i in tr]
            val_recs = [abl_recs[i] for i in val]
            m = geom_vit.build_geometry_vit_model(scale='G-A', geom_config='G4', model_config='V3')
            pred_val = geom_cv.train_geometry_vit(tr_recs, val_recs, m, epochs=15, batch_size=32, lr=3e-4, patience=5, seed=42)
            oof_preds[val] = pred_val

        mets = compute_metrics(y_deform, oof_preds)
        print(f"  {abl:28s} | MAE={mets['mae']:.4f} | R2={mets['r2']:+.4f} | Pearson={mets['pearson_r']:+.4f} | Spearman={mets['spearman_rho']:+.4f}")
        ablation_results.append({
            'ablation_name': abl,
            'evaluation_scheme': 'Family_Grouped_CV',
            'MAE': mets['mae'],
            'RMSE': mets['rmse'],
            'R2': mets['r2'],
            'Pearson_r': mets['pearson_r'],
            'Spearman_rho': mets['spearman_rho'],
            'Delta_R2_vs_Full': round(mets['r2'] - 0.1544, 4)
        })

    df_abl = pd.DataFrame(ablation_results)
    out_csv = Path("results/stage21/STAGE21_TOKEN_ABLATION.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_abl.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Token ablation results written to {out_csv}")
    print(df_abl[['ablation_name', 'MAE', 'R2', 'Pearson_r', 'Spearman_rho', 'Delta_R2_vs_Full']].to_string(index=False))
    print(f"Elapsed time: {time.time() - t0:.2f}s")

if __name__ == '__main__':
    main()
