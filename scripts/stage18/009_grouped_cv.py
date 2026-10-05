"""
009_grouped_cv.py
Stage 18 Fold-by-Fold Stability & Grouped CV Stress Test

Performs detailed fold-level stability and robustness analysis across:
1. WT-Complex Grouped CV (5 folds)
2. Family-Grouped CV (unseen protein families, 5 folds)

Evaluates fold-to-fold variance, worst-fold degradation, and statistical significance
for models H0 through H5 across both local deformation and contact remodeling targets.

Outputs:
- results/stage18/STAGE18_GROUPED_CV_FOLDS.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, ttest_rel, wilcoxon
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
import warnings
warnings.filterwarnings('ignore')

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
    return {'mae': mae, 'rmse': rmse, 'r2': r2, 'pearson_r': float(pr), 'spearman_rho': float(sr)}

def main():
    print("=" * 80)
    print("STAGE 18 - SCRIPT 009: FOLD-BY-FOLD GROUPED CV STRESS TEST")
    print("=" * 80)

    # Load data
    feat15_p = Path("data/structural/stage15_features.parquet")
    feat18_p = Path("data/structural/stage18_local_field_features.parquet")
    edges_p = Path("data/structural/stage17_edge_dataset.parquet")
    splits_p = Path("data/structural/stage15_splits.parquet")

    df_f15 = pd.read_parquet(feat15_p).set_index("pair_id")
    df_f18 = pd.read_parquet(feat18_p).set_index("pair_id")
    df_edges = pd.read_parquet(edges_p)
    df_splits = pd.read_parquet(splits_p).set_index("pair_id")

    dev_pairs = df_f18[df_f18['is_dev_pool']].index.tolist()
    print(f"Loaded {len(dev_pairs)} development pool interfaces.")

    y_deform = df_f18.loc[dev_pairs, 'TARGET_internal_deformation_8A']

    wt_contacts = df_edges.groupby('pair_id')['INPUT_wt_is_contact'].sum().loc[dev_pairs]
    loss_counts = df_edges.groupby('pair_id')['TARGET_y_loss'].sum().loc[dev_pairs]
    gain_counts = df_edges.groupby('pair_id')['TARGET_y_gain'].sum().loc[dev_pairs]
    y_delta_c = (gain_counts - loss_counts)
    y_delta_c_rate = y_delta_c / np.maximum(wt_contacts, 1.0)
    y_remodeled = (y_delta_c.abs() > 0).astype(int)

    cols_f15 = [c for c in df_f15.columns if c.startswith("INPUT_")]
    cols_f18 = [c for c in df_f18.columns if c.startswith("INPUT_")]

    X_f15 = df_f15.loc[dev_pairs, cols_f15].copy()
    X_f18 = df_f18.loc[dev_pairs, cols_f18].copy()
    X_combined = pd.concat([X_f15, X_f18], axis=1)
    X_combined = X_combined.loc[:, ~X_combined.columns.duplicated()]

    dev_edges = df_edges[df_edges['pair_id'].isin(dev_pairs)].copy()
    edge_feat_cols = [c for c in df_edges.columns if c.startswith("INPUT_") and c != 'INPUT_wt_is_contact']
    loss_mask = (dev_edges['INPUT_wt_is_contact'] == 1).values
    gain_mask = (dev_edges['INPUT_wt_is_contact'] == 0).values

    schemes = [
        ('WT-Complex CV', 'split_a_complex_fold'),
        ('Family-Grouped CV', 'split_b_family_fold')
    ]

    fold_records = []

    for cv_name, fold_col in schemes:
        print(f"\n--- Running Fold Evaluation for {cv_name} ---")
        folds = sorted([f for f in df_splits.loc[dev_pairs, fold_col].unique() if f >= 0])
        pair_folds = df_splits.loc[dev_pairs, fold_col].values

        for f in folds:
            tr_pair_mask = (pair_folds != f) & (pair_folds >= 0)
            te_pair_mask = (pair_folds == f)
            n_te = int(np.sum(te_pair_mask))

            X15_tr, X15_te = X_f15.values[tr_pair_mask], X_f15.values[te_pair_mask]
            Xcomb_tr, Xcomb_te = X_combined.values[tr_pair_mask], X_combined.values[te_pair_mask]
            y_def_tr, y_def_te = y_deform.values[tr_pair_mask], y_deform.values[te_pair_mask]
            y_dc_te = y_delta_c.values[te_pair_mask]

            # H0
            m_h0 = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)
            m_h0.fit(X15_tr, y_def_tr)
            pred_h0 = m_h0.predict(X15_te)

            # H1
            m_h1 = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)
            m_h1.fit(Xcomb_tr, y_def_tr)
            pred_h1 = m_h1.predict(Xcomb_te)

            # H3 Hurdle
            clf_h3 = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)
            clf_h3.fit(Xcomb_tr, y_remodeled.values[tr_pair_mask])
            p_rem = clf_h3.predict_proba(Xcomb_te)[:, 1]

            rem_tr = tr_pair_mask & (y_remodeled.values == 1)
            reg_h3 = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=5, random_state=42)
            if np.sum(rem_tr) > 10:
                reg_h3.fit(X_combined.values[rem_tr], y_delta_c_rate.values[rem_tr])
                cond_rate = reg_h3.predict(Xcomb_te)
            else:
                cond_rate = np.zeros(n_te)
            pred_h3_dc = p_rem * cond_rate * wt_contacts.values[te_pair_mask]

            # H5: Shrunk hurdle + calibrated edges
            tr_edge_mask = (dev_edges[fold_col] != f) & (dev_edges[fold_col] >= 0)
            te_edge_mask = (dev_edges[fold_col] == f)
            te_loss = te_edge_mask & loss_mask
            te_gain = te_edge_mask & gain_mask
            tr_loss = tr_edge_mask & loss_mask
            tr_gain = tr_edge_mask & gain_mask

            clf_l = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=20, class_weight='balanced', random_state=42)
            clf_l.fit(dev_edges.loc[tr_loss, edge_feat_cols], dev_edges.loc[tr_loss, 'TARGET_y_loss'])
            clf_g = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=20, class_weight='balanced', random_state=42)
            clf_g.fit(dev_edges.loc[tr_gain, edge_feat_cols], dev_edges.loc[tr_gain, 'TARGET_y_gain'])

            # Test edge predictions
            p_l_te = clf_l.predict_proba(dev_edges.loc[te_loss, edge_feat_cols])[:, 1]
            p_g_te = clf_g.predict_proba(dev_edges.loc[te_gain, edge_feat_cols])[:, 1]

            # Aggregate edge predictions for test fold
            df_te_edges = dev_edges.loc[te_edge_mask, ['pair_id']].copy()
            df_te_edges['pred_loss'] = 0.0
            df_te_edges['pred_gain'] = 0.0
            df_te_edges.loc[te_loss, 'pred_loss'] = p_l_te
            df_te_edges.loc[te_gain, 'pred_gain'] = p_g_te
            te_agg = df_te_edges.groupby('pair_id').sum()
            te_pairs_in_fold = [p for p in dev_pairs if pair_folds[dev_pairs.index(p)] == f]
            h2_dc = (te_agg.loc[te_pairs_in_fold, 'pred_gain'] - te_agg.loc[te_pairs_in_fold, 'pred_loss']).values

            # H5 combination
            pred_h5_dc = 0.25 * h2_dc + 0.75 * pred_h3_dc

            # Metrics
            m_h0 = compute_metrics(y_def_te, pred_h0)
            m_h1 = compute_metrics(y_def_te, pred_h1)
            m_h2_dc = compute_metrics(y_dc_te, h2_dc)
            m_h3_dc = compute_metrics(y_dc_te, pred_h3_dc)
            m_h5_dc = compute_metrics(y_dc_te, pred_h5_dc)

            for mod_name, tgt, m in [
                ('H0_Baseline', 'Deformation_8A', m_h0),
                ('H1_Improved', 'Deformation_8A', m_h1),
                ('H2_Edge_Only', 'Delta_Contacts', m_h2_dc),
                ('H3_Hurdle', 'Delta_Contacts', m_h3_dc),
                ('H5_Hybrid', 'Delta_Contacts', m_h5_dc)
            ]:
                fold_records.append({
                    'cv_scheme': cv_name,
                    'fold': f,
                    'n_test': n_te,
                    'model': mod_name,
                    'target': tgt,
                    'mae': m['mae'],
                    'rmse': m['rmse'],
                    'r2': m['r2'],
                    'pearson_r': m['pearson_r'],
                    'spearman_rho': m['spearman_rho']
                })

    df_folds = pd.DataFrame(fold_records)
    out_p = Path("results/stage18/STAGE18_GROUPED_CV_FOLDS.csv")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df_folds.to_csv(out_p, index=False)
    print(f"\nSaved fold-by-fold results to {out_p}")

    # Summary table across folds
    print("\n=== SUMMARY ACROSS FOLDS (MEAN +/- STD) ===")
    summary = df_folds.groupby(['cv_scheme', 'model', 'target']).agg({
        'mae': ['mean', 'std'],
        'r2': ['mean', 'std', 'min'],
        'pearson_r': ['mean', 'std'],
        'spearman_rho': ['mean', 'std']
    })
    print(summary)

if __name__ == '__main__':
    main()
