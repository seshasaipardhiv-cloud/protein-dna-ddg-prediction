"""
007_interface_size_analysis.py
Stage 18 Interface-Size Normalization & Stratification Benchmark

Evaluates whether contact remodeling prediction is improved by:
1. Normalizing contact changes by WT interface size:
   - Delta C_rate = Delta Contacts / N_WT_contacts
   - Loss_rate = Losses / N_WT_contacts
2. Stratifying models by WT interface size:
   - Small: N_WT_contacts <= 35
   - Medium: 35 < N_WT_contacts <= 70
   - Large: N_WT_contacts > 70

Evaluates both under WT-complex grouped CV and family-grouped CV across Development Pool (N=235).

Output:
- results/stage18/STAGE18_INTERFACE_SIZE_ANALYSIS.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
import warnings
warnings.filterwarnings('ignore')

def compute_regression_metrics(y_true, y_pred):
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
    return {'mae': mae, 'rmse': rmse, 'r2': r2, 'pearson_r': float(pr), 'spearman_rho': float(sr)}

def main():
    print("=" * 80)
    print("STAGE 18 - SCRIPT 007: INTERFACE SIZE NORMALIZATION & STRATIFICATION")
    print("=" * 80)

    edges_p = Path("data/structural/stage17_edge_dataset.parquet")
    repaired_p = Path("results/stage16/STAGE16_REPAIRED_TARGETS.parquet")
    features_p = Path("data/structural/stage15_features.parquet")
    splits_p = Path("data/structural/stage15_splits.parquet")

    df_edges = pd.read_parquet(edges_p)
    df_rep = pd.read_parquet(repaired_p).set_index("pair_id")
    df_feat = pd.read_parquet(features_p).set_index("pair_id")
    df_splits = pd.read_parquet(splits_p).set_index("pair_id")

    # Aggregate ground-truth contact quantities per interface
    wt_contacts = df_edges.groupby('pair_id')['INPUT_wt_is_contact'].sum()
    loss_counts = df_edges.groupby('pair_id')['TARGET_y_loss'].sum()
    gain_counts = df_edges.groupby('pair_id')['TARGET_y_gain'].sum()

    df_data = df_rep[df_rep['is_dev_pool']].copy()
    dev_pairs = df_data.index

    df_data['N_WT_contacts'] = wt_contacts.loc[dev_pairs]
    df_data['n_losses'] = loss_counts.loc[dev_pairs]
    df_data['n_gains'] = gain_counts.loc[dev_pairs]
    df_data['delta_contacts'] = df_data['n_gains'] - df_data['n_losses']

    # Rates
    df_data['delta_c_rate'] = df_data['delta_contacts'] / np.maximum(df_data['N_WT_contacts'], 1.0)
    df_data['loss_rate'] = df_data['n_losses'] / np.maximum(df_data['N_WT_contacts'], 1.0)
    df_data['gain_rate'] = df_data['n_gains'] / np.maximum(df_data['N_WT_contacts'], 1.0)

    # Size strata (Tertiles: <=35, 36-70, >70)
    def assign_stratum(n):
        if n <= 35:
            return 'Small (<=35)'
        elif n <= 70:
            return 'Medium (36-70)'
        else:
            return 'Large (>70)'

    df_data['size_stratum'] = df_data['N_WT_contacts'].apply(assign_stratum)
    df_data['split_a_complex_fold'] = df_splits.loc[dev_pairs, 'split_a_complex_fold']
    df_data['split_b_family_fold'] = df_splits.loc[dev_pairs, 'split_b_family_fold']

    feature_cols = [c for c in df_feat.columns if c.startswith("INPUT_")]
    X_feat = df_feat.loc[dev_pairs, feature_cols].copy()

    print(f"Loaded {len(df_data)} development interfaces.")
    print("Interface size distribution across strata:")
    print(df_data['size_stratum'].value_counts().sort_index())

    results = []

    # 1. WT-Complex Grouped CV: Compare Direct Raw Count vs Rate Normalization
    for cv_type, fold_col in [('WT-Complex CV', 'split_a_complex_fold'), ('Family-Grouped CV', 'split_b_family_fold')]:
        print(f"\n--- Running {cv_type} ---")
        folds = sorted([f for f in df_data[fold_col].unique() if f >= 0])

        oof_raw_pred = np.zeros(len(df_data))
        oof_rate_pred = np.zeros(len(df_data))
        oof_reconstructed_raw = np.zeros(len(df_data))
        oof_loss_raw_pred = np.zeros(len(df_data))
        oof_loss_rate_pred = np.zeros(len(df_data))

        for f in folds:
            tr_mask = (df_data[fold_col] != f) & (df_data[fold_col] >= 0)
            te_mask = (df_data[fold_col] == f)

            X_tr, y_raw_tr = X_feat.loc[tr_mask], df_data.loc[tr_mask, 'delta_contacts']
            X_te, y_raw_te = X_feat.loc[te_mask], df_data.loc[te_mask, 'delta_contacts']
            y_rate_tr = df_data.loc[tr_mask, 'delta_c_rate']
            y_loss_raw_tr = df_data.loc[tr_mask, 'n_losses']
            y_loss_rate_tr = df_data.loc[tr_mask, 'loss_rate']

            # Direct Raw Count GBDT
            m_raw = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)
            m_raw.fit(X_tr, y_raw_tr)
            oof_raw_pred[te_mask] = m_raw.predict(X_te)

            # Normalized Rate GBDT
            m_rate = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)
            m_rate.fit(X_tr, y_rate_tr)
            rate_preds = m_rate.predict(X_te)
            oof_rate_pred[te_mask] = rate_preds
            oof_reconstructed_raw[te_mask] = rate_preds * df_data.loc[te_mask, 'N_WT_contacts'].values

            # Loss raw & loss rate
            m_lraw = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)
            m_lraw.fit(X_tr, y_loss_raw_tr)
            oof_loss_raw_pred[te_mask] = m_lraw.predict(X_te)

            m_lrate = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)
            m_lrate.fit(X_tr, y_loss_rate_tr)
            oof_loss_rate_pred[te_mask] = m_lrate.predict(X_te)

        # Metrics for full pool
        m_raw_count = compute_regression_metrics(df_data['delta_contacts'].values, oof_raw_pred)
        m_rate_model = compute_regression_metrics(df_data['delta_c_rate'].values, oof_rate_pred)
        m_reconstructed = compute_regression_metrics(df_data['delta_contacts'].values, oof_reconstructed_raw)
        m_loss_raw = compute_regression_metrics(df_data['n_losses'].values, oof_loss_raw_pred)
        m_loss_rate = compute_regression_metrics(df_data['loss_rate'].values, oof_loss_rate_pred)

        results.append({
            'cv_scheme': cv_type,
            'stratum': 'All Interfaces (N=235)',
            'target': 'Delta_Contacts (Raw)',
            'model': 'Direct_B4_Raw_Count',
            'N': len(df_data),
            'target_mean': float(df_data['delta_contacts'].mean()),
            'target_std': float(df_data['delta_contacts'].std()),
            **m_raw_count
        })
        results.append({
            'cv_scheme': cv_type,
            'stratum': 'All Interfaces (N=235)',
            'target': 'Delta_C_Rate (Normalized)',
            'model': 'Direct_B4_Normalized_Rate',
            'N': len(df_data),
            'target_mean': float(df_data['delta_c_rate'].mean()),
            'target_std': float(df_data['delta_c_rate'].std()),
            **m_rate_model
        })
        results.append({
            'cv_scheme': cv_type,
            'stratum': 'All Interfaces (N=235)',
            'target': 'Delta_Contacts (Reconstructed from Rate)',
            'model': 'Reconstructed_Raw_from_Rate',
            'N': len(df_data),
            'target_mean': float(df_data['delta_contacts'].mean()),
            'target_std': float(df_data['delta_contacts'].std()),
            **m_reconstructed
        })
        results.append({
            'cv_scheme': cv_type,
            'stratum': 'All Interfaces (N=235)',
            'target': 'Loss_Count (Raw)',
            'model': 'Direct_B4_Loss_Count',
            'N': len(df_data),
            'target_mean': float(df_data['n_losses'].mean()),
            'target_std': float(df_data['n_losses'].std()),
            **m_loss_raw
        })
        results.append({
            'cv_scheme': cv_type,
            'stratum': 'All Interfaces (N=235)',
            'target': 'Loss_Rate (Normalized)',
            'model': 'Direct_B4_Loss_Rate',
            'N': len(df_data),
            'target_mean': float(df_data['loss_rate'].mean()),
            'target_std': float(df_data['loss_rate'].std()),
            **m_loss_rate
        })

        # Stratified evaluation by interface size
        for stratum in ['Small (<=35)', 'Medium (36-70)', 'Large (>70)']:
            s_mask = (df_data['size_stratum'] == stratum).values
            n_sub = int(np.sum(s_mask))
            s_raw_metrics = compute_regression_metrics(df_data.loc[s_mask, 'delta_contacts'].values, oof_raw_pred[s_mask])
            s_recon_metrics = compute_regression_metrics(df_data.loc[s_mask, 'delta_contacts'].values, oof_reconstructed_raw[s_mask])
            s_rate_metrics = compute_regression_metrics(df_data.loc[s_mask, 'delta_c_rate'].values, oof_rate_pred[s_mask])

            results.append({
                'cv_scheme': cv_type,
                'stratum': stratum,
                'target': 'Delta_Contacts (Raw)',
                'model': 'Direct_B4_Raw_Count',
                'N': n_sub,
                'target_mean': float(df_data.loc[s_mask, 'delta_contacts'].mean()),
                'target_std': float(df_data.loc[s_mask, 'delta_contacts'].std()),
                **s_raw_metrics
            })
            results.append({
                'cv_scheme': cv_type,
                'stratum': stratum,
                'target': 'Delta_Contacts (Reconstructed from Rate)',
                'model': 'Reconstructed_Raw_from_Rate',
                'N': n_sub,
                'target_mean': float(df_data.loc[s_mask, 'delta_contacts'].mean()),
                'target_std': float(df_data.loc[s_mask, 'delta_contacts'].std()),
                **s_recon_metrics
            })
            results.append({
                'cv_scheme': cv_type,
                'stratum': stratum,
                'target': 'Delta_C_Rate (Normalized)',
                'model': 'Direct_B4_Normalized_Rate',
                'N': n_sub,
                'target_mean': float(df_data.loc[s_mask, 'delta_c_rate'].mean()),
                'target_std': float(df_data.loc[s_mask, 'delta_c_rate'].std()),
                **s_rate_metrics
            })

    df_res = pd.DataFrame(results)
    out_p = Path("results/stage18/STAGE18_INTERFACE_SIZE_ANALYSIS.csv")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(out_p, index=False)
    print(f"\nSaved interface size benchmark to {out_p}")

    # Summary table print
    print("\n=== INTERFACE SIZE NORMALIZATION SUMMARY (WT-Complex CV) ===")
    sub_wt = df_res[df_res['cv_scheme'] == 'WT-Complex CV']
    for _, r in sub_wt.iterrows():
        print(f"[{r['stratum']:<18}] {r['model']:<28}: MAE = {r['mae']:.3f} | R2 = {r['r2']:+.3f} | Pearson r = {r['pearson_r']:+.3f} | Spearman rho = {r['spearman_rho']:+.3f}")

    print("\n=== INTERFACE SIZE NORMALIZATION SUMMARY (Family-Grouped CV) ===")
    sub_fam = df_res[df_res['cv_scheme'] == 'Family-Grouped CV']
    for _, r in sub_fam.iterrows():
        print(f"[{r['stratum']:<18}] {r['model']:<28}: MAE = {r['mae']:.3f} | R2 = {r['r2']:+.3f} | Pearson r = {r['pearson_r']:+.3f} | Spearman rho = {r['spearman_rho']:+.3f}")

if __name__ == '__main__':
    main()
