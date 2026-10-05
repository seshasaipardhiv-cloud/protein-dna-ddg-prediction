"""
007_grouped_cv.py
Stage 17 Biological Grouping & Leakage Prevention Analysis

Compares structural target prediction across three distinct biological grouping schemes:
1. WT-Complex Grouped CV (GroupKFold on WT_PDB, 5 folds)
2. Biological Mutation Event Grouped CV (GroupKFold on biological_mutation_key, 5 folds)
3. Homologous Family Grouped CV (split_b_family_fold, 5 folds)

Evaluates:
- Internal Deformation (8.0 A neighborhood)
- Aligned C-alpha Displacement (Kabsch)
- Residue-Pair Delta Contacts

Outputs:
- results/stage17/STAGE17_GROUPED_CV_COMPARISON.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
import warnings
warnings.filterwarnings('ignore')

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 5:
        return {'mae': np.nan, 'rmse': np.nan, 'r2': np.nan, 'pearson_r': np.nan, 'spearman_rho': np.nan}
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp))
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {'mae': mae, 'rmse': rmse, 'r2': r2, 'pearson_r': float(pr), 'spearman_rho': float(sr)}

def main():
    print("=" * 80)
    print("STAGE 17 - SCRIPT 007: BIOLOGICAL GROUPING COMPARISON")
    print("=" * 80)

    repaired_p = Path("results/stage16/STAGE16_REPAIRED_TARGETS.parquet")
    features_p = Path("data/structural/stage15_features.parquet")
    splits_p = Path("data/structural/stage15_splits.parquet")
    pairs_p = Path("data/structural/stage14_all_validated_pairs.parquet")

    df_rep = pd.read_parquet(repaired_p).set_index("pair_id")
    df_feat = pd.read_parquet(features_p).set_index("pair_id")
    df_splits = pd.read_parquet(splits_p).set_index("pair_id")
    df_pairs = pd.read_parquet(pairs_p).set_index("pair_id")

    df_all = df_rep.join(df_feat[[c for c in df_feat.columns if c.startswith("INPUT_")]])
    df_all = df_all.join(df_splits[['split_a_complex_fold', 'split_b_family_fold']])
    df_all = df_all.join(df_pairs[['biological_mutation_key']])

    dev_df = df_all[df_all['is_dev_pool']].copy().reset_index()
    print(f"Loaded {len(dev_df)} development pairs.")

    feat_cols = [c for c in dev_df.columns if c.startswith("INPUT_")]
    targets = [
        ('internal_deformation_repaired', 'Internal Deformation (8A)'),
        ('ca_displacement_repaired', 'Ca Displacement (Kabsch)'),
        ('delta_contacts_repaired', 'Delta Contacts (Residue-Pair)')
    ]

    # Set up groups
    dev_df['wt_complex_group'] = dev_df['WT_PDB'].values
    dev_df['bio_event_group'] = dev_df['biological_mutation_key'].fillna(dev_df['pair_id']).values

    schemes = [
        ('WT_Complex_Grouped_CV', dev_df['wt_complex_group'].values, None),
        ('Biological_Event_Grouped_CV', dev_df['bio_event_group'].values, None),
        ('Homologous_Family_Grouped_CV', None, dev_df['split_b_family_fold'].values)
    ]

    results = []

    for tgt_col, tgt_desc in targets:
        y = dev_df[tgt_col].values
        valid_idx = ~np.isnan(y)
        y_valid = y[valid_idx]
        dev_sub = dev_df[valid_idx].copy().reset_index(drop=True)
        X = dev_sub[feat_cols].values

        for scheme_name, grp_arr, fixed_folds in schemes:
            oof = np.zeros(len(dev_sub))

            if fixed_folds is not None:
                ff = fixed_folds[valid_idx]
                folds = sorted([f for f in np.unique(ff) if f >= 0])
                for f in folds:
                    tr = (ff != f)
                    te = (ff == f)
                    model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)
                    model.fit(X[tr], y_valid[tr])
                    oof[te] = model.predict(X[te])
            else:
                gkf = GroupKFold(n_splits=5)
                for tr_idx, te_idx in gkf.split(X, y_valid, groups=grp_arr[valid_idx]):
                    model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)
                    model.fit(X[tr_idx], y_valid[tr_idx])
                    oof[te_idx] = model.predict(X[te_idx])

            m = compute_metrics(y_valid, oof)
            results.append({
                'Target': tgt_desc,
                'Grouping_Scheme': scheme_name,
                'N_Obs': len(y_valid),
                'MAE': m['mae'],
                'RMSE': m['rmse'],
                'R2': m['r2'],
                'Pearson_r': m['pearson_r'],
                'Spearman_rho': m['spearman_rho']
            })
            print(f"{tgt_desc[:20]:20s} | {scheme_name:28s} | MAE={m['mae']:.3f}, R2={m['r2']:+.3f}, r={m['pearson_r']:+.3f}")

    df_res = pd.DataFrame(results)
    out_csv = Path("results/stage17/STAGE17_GROUPED_CV_COMPARISON.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(out_csv, index=False)
    print(f"\nSaved grouped CV comparison to {out_csv}")

if __name__ == '__main__':
    main()
