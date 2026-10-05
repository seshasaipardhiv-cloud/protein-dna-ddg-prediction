"""
006_edge_count_shrinkage.py
Stage 18 Edge-to-Count Variance Reduction & Shrinkage Benchmark

Tests variance reduction techniques to resolve the accumulated variance and count offset
observed in naive edge probability summation:
- C0: Raw edge summation (sum p_gain - sum p_loss)
- C1: Calibrated edge summation (Platt-scaled edge probabilities)
- C2: Empirical Bayes shrinkage toward zero (optimal lambda * E[Delta C])
- C3: Interface-size normalized aggregation (Delta C_rate * N_WT)
- C4: Two-stage hurdle aggregation (P(remodeling) * E_shrunk[Delta C])

Evaluates under 5-fold WT-complex grouped CV across Development Pool interfaces (N=235).
Compares against Direct B4 count regression and B0 Zero-Change baseline.

Outputs:
- results/stage18/STAGE18_EDGE_COUNT_RECONSTRUCTION.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
import warnings
warnings.filterwarnings('ignore')

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp))
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {'mae': mae, 'rmse': rmse, 'r2': r2, 'pearson_r': float(pr), 'spearman_rho': float(sr)}

def main():
    print("=" * 80)
    print("STAGE 18 - SCRIPT 006: EDGE-TO-COUNT SHRINKAGE & VARIANCE REDUCTION")
    print("=" * 80)

    edges_p = Path("data/structural/stage17_edge_dataset.parquet")
    repaired_p = Path("results/stage16/STAGE16_REPAIRED_TARGETS.parquet")
    features_p = Path("data/structural/stage15_features.parquet")
    splits_p = Path("data/structural/stage15_splits.parquet")

    df_edges = pd.read_parquet(edges_p)
    df_rep = pd.read_parquet(repaired_p).set_index("pair_id")
    df_feat = pd.read_parquet(features_p).set_index("pair_id")
    df_splits = pd.read_parquet(splits_p).set_index("pair_id")

    dev_pairs = df_rep[df_rep['is_dev_pool']].index.tolist()
    print(f"Loaded {len(dev_pairs)} development interfaces.")

    dev_edges = df_edges[df_edges['pair_id'].isin(dev_pairs)].copy()
    edge_feat_cols = [c for c in df_edges.columns if c.startswith("INPUT_") and c != 'INPUT_wt_is_contact']
    pair_feat_cols = [c for c in df_feat.columns if c.startswith("INPUT_")]

    fold_col = 'split_a_complex_fold'
    folds = sorted([f for f in dev_edges[fold_col].unique() if f >= 0])

    # Out-of-fold probability holders
    oof_p_loss_raw = np.zeros(len(dev_edges))
    oof_p_gain_raw = np.zeros(len(dev_edges))
    oof_p_loss_cal = np.zeros(len(dev_edges))
    oof_p_gain_cal = np.zeros(len(dev_edges))

    loss_mask = (dev_edges['INPUT_wt_is_contact'] == 1).values
    gain_mask = (dev_edges['INPUT_wt_is_contact'] == 0).values

    print("Fitting out-of-fold edge classifiers across 5 folds...")
    for f in folds:
        tr_m = (dev_edges[fold_col] != f) & (dev_edges[fold_col] >= 0)
        te_m = (dev_edges[fold_col] == f)

        # Loss model
        tr_loss = tr_m & loss_mask
        te_loss = te_m & loss_mask

        clf_loss = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=20, class_weight='balanced', random_state=42)
        clf_loss.fit(dev_edges.loc[tr_loss, edge_feat_cols], dev_edges.loc[tr_loss, 'TARGET_y_loss'])
        p_loss_raw_te = clf_loss.predict_proba(dev_edges.loc[te_loss, edge_feat_cols])[:, 1]
        oof_p_loss_raw[te_loss] = p_loss_raw_te

        p_loss_raw_tr = clf_loss.predict_proba(dev_edges.loc[tr_loss, edge_feat_cols])[:, 1]
        eps = 1e-6
        lr_loss = LogisticRegression(C=1.0)
        lr_loss.fit(logit(np.clip(p_loss_raw_tr, eps, 1 - eps)).reshape(-1, 1), dev_edges.loc[tr_loss, 'TARGET_y_loss'])
        oof_p_loss_cal[te_loss] = lr_loss.predict_proba(logit(np.clip(p_loss_raw_te, eps, 1 - eps)).reshape(-1, 1))[:, 1]

        # Gain model
        tr_gain = tr_m & gain_mask
        te_gain = te_m & gain_mask

        clf_gain = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=20, class_weight='balanced', random_state=42)
        clf_gain.fit(dev_edges.loc[tr_gain, edge_feat_cols], dev_edges.loc[tr_gain, 'TARGET_y_gain'])
        p_gain_raw_te = clf_gain.predict_proba(dev_edges.loc[te_gain, edge_feat_cols])[:, 1]
        oof_p_gain_raw[te_gain] = p_gain_raw_te

        p_gain_raw_tr = clf_gain.predict_proba(dev_edges.loc[tr_gain, edge_feat_cols])[:, 1]
        lr_gain = LogisticRegression(C=1.0)
        lr_gain.fit(logit(np.clip(p_gain_raw_tr, eps, 1 - eps)).reshape(-1, 1), dev_edges.loc[tr_gain, 'TARGET_y_gain'])
        oof_p_gain_cal[te_gain] = lr_gain.predict_proba(logit(np.clip(p_gain_raw_te, eps, 1 - eps)).reshape(-1, 1))[:, 1]

    dev_edges['p_loss_raw'] = oof_p_loss_raw
    dev_edges['p_gain_raw'] = oof_p_gain_raw
    dev_edges['p_loss_cal'] = oof_p_loss_cal
    dev_edges['p_gain_cal'] = oof_p_gain_cal

    # Aggregate per interface
    interface_rows = []
    for pid in dev_pairs:
        pe = dev_edges[dev_edges['pair_id'] == pid]
        wt_conts = pe[pe['INPUT_wt_is_contact'] == 1]
        wt_non = pe[pe['INPUT_wt_is_contact'] == 0]
        n_wt = len(wt_conts)

        sum_loss_raw = wt_conts['p_loss_raw'].sum()
        sum_gain_raw = wt_non['p_gain_raw'].sum()
        sum_loss_cal = wt_conts['p_loss_cal'].sum()
        sum_gain_cal = wt_non['p_gain_cal'].sum()

        interface_rows.append({
            'pair_id': pid,
            'WT_PDB': df_rep.loc[pid, 'WT_PDB'],
            'split_a_complex_fold': df_splits.loc[pid, 'split_a_complex_fold'],
            'N_wt_contacts': n_wt,
            'true_delta_contacts': df_rep.loc[pid, 'delta_contacts_repaired'],
            'pred_c0_raw': sum_gain_raw - sum_loss_raw,
            'pred_c1_cal': sum_gain_cal - sum_loss_cal
        })

    df_inf = pd.DataFrame(interface_rows).set_index("pair_id")

    # Fit shrinkage parameter lambda on training folds
    oof_c2_shrunk = np.zeros(len(df_inf))
    oof_c3_norm = np.zeros(len(df_inf))
    oof_c4_hurdle = np.zeros(len(df_inf))
    oof_direct_b4 = np.zeros(len(df_inf))

    y_true_all = df_inf['true_delta_contacts'].values
    pair_folds = df_inf['split_a_complex_fold'].values

    for f in folds:
        tr_p_m = (pair_folds != f)
        te_p_m = (pair_folds == f)

        # C2: Empirical shrinkage factor lambda
        c1_tr = df_inf.loc[tr_p_m, 'pred_c1_cal'].values
        y_tr = y_true_all[tr_p_m]
        # Linear regression without intercept: y ~ lambda * c1
        lambda_opt = float(np.sum(c1_tr * y_tr) / (np.sum(c1_tr ** 2) + 1e-4))
        lambda_opt = np.clip(lambda_opt, 0.0, 1.0)
        oof_c2_shrunk[te_p_m] = lambda_opt * df_inf.loc[te_p_m, 'pred_c1_cal'].values

        # C3: Rate-based shrinkage: scale by N_wt
        n_wt_tr = df_inf.loc[tr_p_m, 'N_wt_contacts'].values
        rate_tr = c1_tr / np.maximum(1, n_wt_tr)
        rate_true_tr = y_tr / np.maximum(1, n_wt_tr)
        gamma_opt = float(np.sum(rate_tr * rate_true_tr) / (np.sum(rate_tr ** 2) + 1e-4))
        gamma_opt = np.clip(gamma_opt, 0.0, 1.0)
        
        n_wt_te = df_inf.loc[te_p_m, 'N_wt_contacts'].values
        rate_te = df_inf.loc[te_p_m, 'pred_c1_cal'].values / np.maximum(1, n_wt_te)
        oof_c3_norm[te_p_m] = gamma_opt * rate_te * n_wt_te

        # C4: Hurdle aggregation
        # Stage A hurdle probability
        dev_feat_tr = df_feat.loc[dev_pairs].loc[tr_p_m, pair_feat_cols].values
        dev_feat_te = df_feat.loc[dev_pairs].loc[te_p_m, pair_feat_cols].values
        y_rem_tr = (np.abs(y_tr) > 0).astype(int)
        
        clf_h = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=10, min_samples_leaf=10, random_state=42)
        if len(np.unique(y_rem_tr)) > 1:
            clf_h.fit(dev_feat_tr, y_rem_tr)
            p_rem_te = clf_h.predict_proba(dev_feat_te)[:, 1]
        else:
            p_rem_te = np.ones(len(dev_feat_te))
        oof_c4_hurdle[te_p_m] = p_rem_te * oof_c2_shrunk[te_p_m]

        # Direct B4 count regressor
        reg_b4 = HistGradientBoostingRegressor(loss='squared_error', max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)
        reg_b4.fit(dev_feat_tr, y_tr)
        oof_direct_b4[te_p_m] = reg_b4.predict(dev_feat_te)

    df_inf['pred_c2_shrunk'] = oof_c2_shrunk
    df_inf['pred_c3_norm'] = oof_c3_norm
    df_inf['pred_c4_hurdle'] = oof_c4_hurdle
    df_inf['pred_direct_b4'] = oof_direct_b4
    df_inf['pred_b0'] = 0.0

    models = [
        ('B0_Zero_Change', 'Zero-change baseline (y = 0)', df_inf['pred_b0'].values),
        ('Direct_B4_GBDT', 'Direct B4 GBDT count regression', df_inf['pred_direct_b4'].values),
        ('C0_Raw_Edge_Sum', 'Raw edge summation: sum(p_gain) - sum(p_loss)', df_inf['pred_c0_raw'].values),
        ('C1_Calibrated_Sum', 'Platt-calibrated edge summation', df_inf['pred_c1_cal'].values),
        ('C2_Empirical_Shrinkage', 'Optimal empirical Bayes shrinkage lambda * C1', df_inf['pred_c2_shrunk'].values),
        ('C3_Size_Normalized_Rate', 'Interface-size normalized rate aggregation', df_inf['pred_c3_norm'].values),
        ('C4_Hurdle_Aggregation', 'Two-stage hurdle P(rem) * C2', df_inf['pred_c4_hurdle'].values)
    ]

    results = []
    print("\n--- Edge-to-Count Shrinkage & Reconstruction Results (N=235) ---")
    for m_id, desc, preds in models:
        m = compute_metrics(y_true_all, preds)
        results.append({
            'Model_ID': m_id,
            'Description': desc,
            'MAE': m['mae'],
            'RMSE': m['rmse'],
            'R2': m['r2'],
            'Pearson_r': m['pearson_r'],
            'Spearman_rho': m['spearman_rho']
        })
        print(f"{m_id:25s}: MAE = {m['mae']:.2f} | RMSE = {m['rmse']:.2f} | R2 = {m['r2']:+.3f} | Pearson r = {m['pearson_r']:+.3f} | Spearman rho = {m['spearman_rho']:+.3f}")

    df_res = pd.DataFrame(results)
    out_csv = Path("results/stage18/STAGE18_EDGE_COUNT_RECONSTRUCTION.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"\nSaved edge-to-count reconstruction benchmark to {out_csv}")

if __name__ == '__main__':
    main()
