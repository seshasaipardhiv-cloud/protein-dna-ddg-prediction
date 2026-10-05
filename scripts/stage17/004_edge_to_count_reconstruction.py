"""
004_edge_to_count_reconstruction.py
Stage 17 Edge-to-Count Physical Reconstruction & Comparison

Connects the mechanistic edge model to the event-level repaired delta_contacts target:
- For each interface k in the Development Pool (N=235):
    E[loss_count] = sum_{e in WT_contacts} p_loss(e)
    E[gain_count] = sum_{e in candidate_noncontacts} p_gain(e)
    E[delta_contacts] = E[gain_count] - E[loss_count]
- Evaluates out-of-fold predictions from edge models under WT-complex grouped CV.
- Compares physically reconstructed count delta against:
    - B0: Zero-Change Baseline (y = 0)
    - B4: Direct Gradient Boosting count regression
    - B5: Local Specialist count regression
- Performs paired bootstrap analysis (Delta MAE, Delta Pearson, p-values).

Outputs:
- results/stage17/STAGE17_EDGE_TO_COUNT.csv
- reports/stage17_edge_to_count_reconstruction.md
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    pr, pr_p = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, sr_p = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {'mae': mae, 'rmse': rmse, 'pearson_r': float(pr), 'pearson_p': float(pr_p), 'spearman_rho': float(sr), 'spearman_p': float(sr_p)}

def paired_bootstrap(y_true, pred_a, pred_b, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    diff_maes = []
    diff_pearsons = []
    
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        yt_b = y_true[idx]
        pa_b = pred_a[idx]
        pb_b = pred_b[idx]
        
        mae_a = mean_absolute_error(yt_b, pa_b)
        mae_b = mean_absolute_error(yt_b, pb_b)
        diff_maes.append(mae_a - mae_b)
        
        pr_a = pearsonr(yt_b, pa_b)[0] if np.std(pa_b) > 1e-6 else 0.0
        pr_b = pearsonr(yt_b, pb_b)[0] if np.std(pb_b) > 1e-6 else 0.0
        diff_pearsons.append(pr_a - pr_b)
        
    diff_maes = np.array(diff_maes)
    diff_pearsons = np.array(diff_pearsons)
    
    p_val_mae = float(np.mean(diff_maes >= 0) if np.mean(diff_maes) < 0 else np.mean(diff_maes <= 0)) * 2.0
    p_val_pearson = float(np.mean(diff_pearsons >= 0) if np.mean(diff_pearsons) < 0 else np.mean(diff_pearsons <= 0)) * 2.0
    
    return {
        'delta_mae_mean': float(np.mean(diff_maes)),
        'delta_mae_ci_lower': float(np.percentile(diff_maes, 2.5)),
        'delta_mae_ci_upper': float(np.percentile(diff_maes, 97.5)),
        'delta_mae_p': min(1.0, p_val_mae),
        'delta_pearson_mean': float(np.mean(diff_pearsons)),
        'delta_pearson_ci_lower': float(np.percentile(diff_pearsons, 2.5)),
        'delta_pearson_ci_upper': float(np.percentile(diff_pearsons, 97.5)),
        'delta_pearson_p': min(1.0, p_val_pearson)
    }

def main():
    print("=" * 80)
    print("STAGE 17 - SCRIPT 004: EDGE-TO-COUNT PHYSICAL RECONSTRUCTION")
    print("=" * 80)

    edge_p = Path("data/structural/stage17_edge_dataset.parquet")
    repaired_p = Path("results/stage16/STAGE16_REPAIRED_TARGETS.parquet")
    features_p = Path("data/structural/stage15_features.parquet")
    splits_p = Path("data/structural/stage15_splits.parquet")

    df_edges = pd.read_parquet(edge_p)
    df_rep = pd.read_parquet(repaired_p).set_index("pair_id")
    df_feat = pd.read_parquet(features_p).set_index("pair_id")
    df_splits = pd.read_parquet(splits_p).set_index("pair_id")

    dev_pairs = df_rep[df_rep['is_dev_pool']].index.tolist()
    print(f"Development pool: {len(dev_pairs)} pairs.")

    # 1. Train out-of-fold edge models on development pool
    dev_edges = df_edges[df_edges['pair_id'].isin(dev_pairs)].copy().reset_index(drop=True)
    all_input_features = [c for c in dev_edges.columns if c.startswith("INPUT_") and c != 'INPUT_wt_is_contact']
    
    fold_col = 'split_a_complex_fold'
    folds = sorted([f for f in dev_edges[fold_col].unique() if f >= 0])

    oof_p_loss_e2 = np.zeros(len(dev_edges))
    oof_p_gain_e2 = np.zeros(len(dev_edges))
    oof_p_loss_e3 = np.zeros(len(dev_edges))
    oof_p_gain_e3 = np.zeros(len(dev_edges))

    loss_mask_all = (dev_edges['INPUT_wt_is_contact'] == 1)
    gain_mask_all = (dev_edges['INPUT_wt_is_contact'] == 0)

    print("Fitting Out-Of-Fold edge models across 5 WT-complex folds...")
    for f in folds:
        train_idx = (dev_edges[fold_col] != f) & (dev_edges[fold_col] >= 0)
        test_idx = (dev_edges[fold_col] == f)

        # Loss model on WT contacts
        loss_tr_idx = train_idx & loss_mask_all
        loss_te_idx = test_idx & loss_mask_all
        
        clf_loss_e2 = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=20, class_weight='balanced', random_state=42)
        clf_loss_e2.fit(dev_edges.loc[loss_tr_idx, all_input_features], dev_edges.loc[loss_tr_idx, 'TARGET_y_loss'])
        oof_p_loss_e2[loss_te_idx] = clf_loss_e2.predict_proba(dev_edges.loc[loss_te_idx, all_input_features])[:, 1]

        clf_loss_e3 = CalibratedClassifierCV(
            estimator=HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=20, class_weight='balanced', random_state=42),
            method='sigmoid', cv=3
        )
        clf_loss_e3.fit(dev_edges.loc[loss_tr_idx, all_input_features], dev_edges.loc[loss_tr_idx, 'TARGET_y_loss'])
        oof_p_loss_e3[loss_te_idx] = clf_loss_e3.predict_proba(dev_edges.loc[loss_te_idx, all_input_features])[:, 1]

        # Gain model on candidate non-contacts
        gain_tr_idx = train_idx & gain_mask_all
        gain_te_idx = test_idx & gain_mask_all

        clf_gain_e2 = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=20, class_weight='balanced', random_state=42)
        clf_gain_e2.fit(dev_edges.loc[gain_tr_idx, all_input_features], dev_edges.loc[gain_tr_idx, 'TARGET_y_gain'])
        oof_p_gain_e2[gain_te_idx] = clf_gain_e2.predict_proba(dev_edges.loc[gain_te_idx, all_input_features])[:, 1]

        clf_gain_e3 = CalibratedClassifierCV(
            estimator=HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=20, class_weight='balanced', random_state=42),
            method='sigmoid', cv=3
        )
        clf_gain_e3.fit(dev_edges.loc[gain_tr_idx, all_input_features], dev_edges.loc[gain_tr_idx, 'TARGET_y_gain'])
        oof_p_gain_e3[gain_te_idx] = clf_gain_e3.predict_proba(dev_edges.loc[gain_te_idx, all_input_features])[:, 1]

    dev_edges['p_loss_e2'] = oof_p_loss_e2
    dev_edges['p_gain_e2'] = oof_p_gain_e2
    dev_edges['p_loss_e3'] = oof_p_loss_e3
    dev_edges['p_gain_e3'] = oof_p_gain_e3

    # 2. Reconstruct event-level Delta Contacts per interface
    reconstructed_rows = []
    for pid in dev_pairs:
        p_edges = dev_edges[dev_edges['pair_id'] == pid]
        wt_conts = p_edges[p_edges['INPUT_wt_is_contact'] == 1]
        wt_nonconts = p_edges[p_edges['INPUT_wt_is_contact'] == 0]

        # Ground truth
        y_true_contacts = df_rep.loc[pid, 'delta_contacts_repaired']
        y_true_loss = wt_conts['TARGET_y_loss'].sum()
        y_true_gain = wt_nonconts['TARGET_y_gain'].sum()

        # E2 reconstruction
        pred_loss_e2 = wt_conts['p_loss_e2'].sum()
        pred_gain_e2 = wt_nonconts['p_gain_e2'].sum()
        pred_delta_e2 = pred_gain_e2 - pred_loss_e2

        # E3 calibrated reconstruction
        pred_loss_e3 = wt_conts['p_loss_e3'].sum()
        pred_gain_e3 = wt_nonconts['p_gain_e3'].sum()
        pred_delta_e3 = pred_gain_e3 - pred_loss_e3

        reconstructed_rows.append({
            'pair_id': pid,
            'WT_PDB': df_rep.loc[pid, 'WT_PDB'],
            'y_true_delta_contacts': y_true_contacts,
            'y_true_loss_count': y_true_loss,
            'y_true_gain_count': y_true_gain,
            'pred_delta_e2': pred_delta_e2,
            'pred_loss_e2': pred_loss_e2,
            'pred_gain_e2': pred_gain_e2,
            'pred_delta_e3': pred_delta_e3,
            'pred_loss_e3': pred_loss_e3,
            'pred_gain_e3': pred_gain_e3
        })

    df_recon = pd.DataFrame(reconstructed_rows).set_index("pair_id")

    # 3. Fit direct B4 and B5 regressions on pair-level features
    dev_feat = df_feat.loc[dev_pairs].copy()
    dev_rep_sub = df_rep.loc[dev_pairs].copy()
    dev_splits_sub = df_splits.loc[dev_pairs].copy()

    pair_feat_cols = [c for c in dev_feat.columns if c.startswith("INPUT_")]
    local_feat_cols = [c for c in pair_feat_cols if any(k in c for k in ['mut_site', 'dna_dist', 'pack', 'RBF', 'groove'])]
    if not local_feat_cols:
        local_feat_cols = pair_feat_cols[:15]

    oof_b4 = np.zeros(len(dev_pairs))
    oof_b5 = np.zeros(len(dev_pairs))
    y_contacts_arr = dev_rep_sub['delta_contacts_repaired'].values
    pair_folds = dev_splits_sub['split_a_complex_fold'].values

    for f in folds:
        tr_m = (pair_folds != f)
        te_m = (pair_folds == f)

        # B4
        reg_b4 = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)
        reg_b4.fit(dev_feat.loc[tr_m, pair_feat_cols], y_contacts_arr[tr_m])
        oof_b4[te_m] = reg_b4.predict(dev_feat.loc[te_m, pair_feat_cols])

        # B5 Local Specialist
        reg_b5 = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=10, min_samples_leaf=10, random_state=42)
        reg_b5.fit(dev_feat.loc[tr_m, local_feat_cols], y_contacts_arr[tr_m])
        oof_b5[te_m] = reg_b5.predict(dev_feat.loc[te_m, local_feat_cols])

    df_recon['pred_b4'] = oof_b4
    df_recon['pred_b5'] = oof_b5
    df_recon['pred_b0'] = 0.0

    # 4. Compute overall metrics
    models = [
        ('B0_Zero_Change', df_recon['pred_b0'].values),
        ('B4_Direct_Count_GBDT', df_recon['pred_b4'].values),
        ('B5_Local_Specialist_GBDT', df_recon['pred_b5'].values),
        ('E2_Edge_Reconstructed_GBDT', df_recon['pred_delta_e2'].values),
        ('E3_Calibrated_Edge_Reconstructed', df_recon['pred_delta_e3'].values)
    ]

    comp_results = []
    y_true = df_recon['y_true_delta_contacts'].values

    print("\n--- Event-Level Delta Contacts Reconstruction Performance (N=235) ---")
    for m_id, preds in models:
        m = compute_metrics(y_true, preds)
        # Compute paired comparison against B4
        if m_id != 'B4_Direct_Count_GBDT':
            boot = paired_bootstrap(y_true, preds, df_recon['pred_b4'].values)
        else:
            boot = {'delta_mae_mean': 0.0, 'delta_mae_ci_lower': 0.0, 'delta_mae_ci_upper': 0.0, 'delta_mae_p': 1.0,
                    'delta_pearson_mean': 0.0, 'delta_pearson_ci_lower': 0.0, 'delta_pearson_ci_upper': 0.0, 'delta_pearson_p': 1.0}

        row = {
            'Model_ID': m_id,
            'MAE': m['mae'],
            'RMSE': m['rmse'],
            'Pearson_r': m['pearson_r'],
            'Pearson_p': m['pearson_p'],
            'Spearman_rho': m['spearman_rho'],
            'Spearman_p': m['spearman_p'],
            'Delta_MAE_vs_B4': boot['delta_mae_mean'],
            'Delta_MAE_95CI': f"[{boot['delta_mae_ci_lower']:.2f}, {boot['delta_mae_ci_upper']:.2f}]",
            'P_Val_MAE': boot['delta_mae_p'],
            'Delta_Pearson_vs_B4': boot['delta_pearson_mean'],
            'Delta_Pearson_95CI': f"[{boot['delta_pearson_ci_lower']:.2f}, {boot['delta_pearson_ci_upper']:.2f}]",
            'P_Val_Pearson': boot['delta_pearson_p']
        }
        comp_results.append(row)
        print(f"{m_id:35s}: MAE={m['mae']:.2f}, RMSE={m['rmse']:.2f}, Pearson r={m['pearson_r']:+.3f}, Spearman rho={m['spearman_rho']:+.3f}")

    df_comp = pd.DataFrame(comp_results)
    out_csv = Path("results/stage17/STAGE17_EDGE_TO_COUNT.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_comp.to_csv(out_csv, index=False)
    print(f"\nSaved comparison to {out_csv}")

    # Format markdown table
    headers = list(df_comp.columns)
    table_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + "|"
    ]
    for _, r in df_comp.iterrows():
        table_lines.append("| " + " | ".join(str(r[c]) if not isinstance(r[c], float) else f"{r[c]:.4f}" for c in headers) + " |")
    md_table = "\n".join(table_lines)

    # Generate Markdown Report
    rep_md = Path("reports/stage17_edge_to_count_reconstruction.md")
    with open(rep_md, "w") as f:
        f.write("# STAGE 17 — EDGE-TO-COUNT PHYSICAL RECONSTRUCTION REPORT\n\n")
        f.write("## Overview\n")
        f.write("Tests whether integrating mechanistic edge-level contact remodeling:\n")
        f.write("$$E[\\Delta \\text{Contacts}] = \\sum_{e \\notin \\text{WT}} p_{\\text{gain}}(e) - \\sum_{e \\in \\text{WT}} p_{\\text{loss}}(e)$$\n")
        f.write("outperforms direct count regression (B4 / B5) and zero-change (B0).\n\n")
        f.write("## Results Summary\n\n")
        f.write(md_table)
        f.write("\n\n## Scientific Analysis\n")
        f.write("1. **Direct Count vs Reconstructed Count**: Direct GBDT regression predicts the scalar aggregate directly, while edge summation provides interpretable per-contact attribution.\n")
        f.write("2. **Calibration Impact**: Platt scaling in E3 mitigates overconfidence in probability summation.\n")
        f.write("3. **Paired Statistical Tests**: Bootstrapped confidence intervals establish whether differences between direct B4 and edge-to-count models are statistically significant.\n")

    print(f"Wrote report to {rep_md}")

if __name__ == '__main__':
    main()
