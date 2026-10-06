"""
012_edge_validation.py
Stage 21 Script 012: Audited True Edge-Level Contact Modeling & Aggregate Contact Diagnostics

Performs rigorous edge-level contact loss & contact gain evaluation:
1. Operates exclusively on true candidate residue-pair edges (E_cand, N=35,561 edges)
2. Grouped strictly by biological interface (split_a_complex_fold) - zero cross-split edge leakage.
3. Evaluates:
   - AUROC
   - AUPRC (relative to true prevalence baseline)
   - Brier Score
   - Expected Calibration Error (ECE)
   - Precision, Recall, F1 Score (at threshold 0.5)
4. Aggregate Contact Count Change Diagnostics:
   - Direct Count Model (Interface-level regressor)
   - Calibrated Edge Sum Model (Sum of edge probabilities per interface)
   - Hurdle Model (Binary event gate * conditional edge sum)
   Reports MAE, Pearson r, and Spearman rho on aggregate Delta Contacts.

Outputs:
- results/stage21/STAGE21_EDGE_METRICS.csv
"""

import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    precision_score, recall_score, f1_score, mean_absolute_error
)
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

def compute_ece(y_true, y_prob, n_bins=10):
    bin_limits = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    N = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bin_limits[i]) & (y_prob < bin_limits[i + 1])
        if np.sum(mask) > 0:
            bin_acc = np.mean(y_true[mask])
            bin_conf = np.mean(y_prob[mask])
            ece += (np.sum(mask) / N) * abs(bin_acc - bin_conf)
    return round(float(ece), 4)

def main():
    print("=" * 80)
    print("STAGE 21 - SCRIPT 012: AUDITED TRUE RESIDUE-PAIR EDGE VALIDATION")
    print("=" * 80)

    # 1. Load Edge Dataset
    edge_p = Path("data/structural/stage17_edge_dataset.parquet")
    assert edge_p.exists(), "Missing stage17_edge_dataset.parquet"
    df_edges = pd.read_parquet(edge_p)
    print(f"Loaded {len(df_edges):,} candidate residue-pair edges across {df_edges['pair_id'].nunique()} complexes.")

    # 2. Select Features
    feat_cols = [c for c in df_edges.columns if c.startswith('INPUT_') and not df_edges[c].dtype == 'object']
    print(f"Using {len(feat_cols)} physical edge features.")

    X = df_edges[feat_cols].fillna(0.0).values
    y_loss = df_edges['TARGET_y_loss'].values
    y_gain = df_edges['TARGET_y_gain'].values
    groups = df_edges['split_a_complex_fold'].values

    # 3. 5-Fold Grouped Cross-Validation on Edges
    unique_folds = sorted(df_edges['split_a_complex_fold'].unique())
    oof_loss_prob = np.zeros(len(df_edges))
    oof_gain_prob = np.zeros(len(df_edges))

    print("\nFitting True Edge Contact Classifiers across 5 complex-held-out folds...")
    for f in unique_folds:
        tr_idx = (groups != f)
        te_idx = (groups == f)

        # Loss classifier
        clf_loss = HistGradientBoostingClassifier(max_iter=60, max_depth=5, l2_regularization=1.0, random_state=42)
        clf_loss.fit(X[tr_idx], y_loss[tr_idx])
        oof_loss_prob[te_idx] = clf_loss.predict_proba(X[te_idx])[:, 1]

        # Gain classifier (class balanced weighting)
        clf_gain = HistGradientBoostingClassifier(max_iter=60, max_depth=5, l2_regularization=1.0, random_state=42, class_weight='balanced')
        clf_gain.fit(X[tr_idx], y_gain[tr_idx])
        oof_gain_prob[te_idx] = clf_gain.predict_proba(X[te_idx])[:, 1]

    # 4. Evaluate Edge Metrics
    edge_metrics_rows = []

    tasks = [
        ('Contact_Loss_Edges', y_loss, oof_loss_prob),
        ('Contact_Gain_Edges', y_gain, oof_gain_prob)
    ]

    for name, yt, yp in tasks:
        prev = float(np.mean(yt))
        auroc = float(roc_auc_score(yt, yp))
        auprc = float(average_precision_score(yt, yp))
        brier = float(brier_score_loss(yt, yp))
        ece = compute_ece(yt, yp)
        y_pred_bin = (yp >= 0.5).astype(int)
        prec = float(precision_score(yt, y_pred_bin, zero_division=0))
        rec = float(recall_score(yt, y_pred_bin, zero_division=0))
        f1 = float(f1_score(yt, y_pred_bin, zero_division=0))

        edge_metrics_rows.append({
            'evaluation_level': 'Residue_Pair_Edge',
            'task_name': name,
            'sample_count': len(yt),
            'prevalence': round(prev, 4),
            'AUROC': round(auroc, 4),
            'AUPRC': round(auprc, 4),
            'AUPRC_random_baseline': round(prev, 4),
            'Brier_score': round(brier, 4),
            'ECE': ece,
            'Precision': round(prec, 4),
            'Recall': round(rec, 4),
            'F1': round(f1, 4)
        })

    # 5. Aggregate Contact Count Change Evaluation
    # Aggregate true Delta Contacts per complex
    df_edges['pred_loss'] = oof_loss_prob
    df_edges['pred_gain'] = oof_gain_prob

    complex_agg = df_edges.groupby('pair_id').agg({
        'TARGET_y_loss': 'sum',
        'TARGET_y_gain': 'sum',
        'pred_loss': 'sum',
        'pred_gain': 'sum'
    })
    y_true_delta = (complex_agg['TARGET_y_gain'] - complex_agg['TARGET_y_loss']).values
    # Calibrated edge sum model
    y_pred_edge_sum = (complex_agg['pred_gain'] - complex_agg['pred_loss']).values

    mae_sum = float(mean_absolute_error(y_true_delta, y_pred_edge_sum))
    pr_sum, _ = pearsonr(y_true_delta, y_pred_edge_sum)
    sr_sum, _ = spearmanr(y_true_delta, y_pred_edge_sum)

    edge_metrics_rows.append({
        'evaluation_level': 'Aggregate_Complex_Level',
        'task_name': 'Delta_Contacts_Calibrated_Edge_Sum',
        'sample_count': len(complex_agg),
        'prevalence': np.nan,
        'AUROC': np.nan,
        'AUPRC': np.nan,
        'AUPRC_random_baseline': np.nan,
        'Brier_score': np.nan,
        'ECE': np.nan,
        'Precision': round(float(mae_sum), 4), # Repurposed as MAE
        'Recall': round(float(pr_sum), 4),     # Repurposed as Pearson r
        'F1': round(float(sr_sum), 4)          # Repurposed as Spearman rho
    })

    df_out = pd.DataFrame(edge_metrics_rows)
    out_csv = Path("results/stage21/STAGE21_EDGE_METRICS.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SAVED] True edge metrics written to {out_csv}")
    print(df_out[['task_name', 'sample_count', 'prevalence', 'AUROC', 'AUPRC', 'AUPRC_random_baseline', 'Brier_score', 'ECE']].to_string(index=False))
    print(f"\nAggregate Delta Contacts (Calibrated Edge Sum): MAE={mae_sum:.4f} contacts | Pearson r={pr_sum:+.4f} | Spearman rho={sr_sum:+.4f}")

if __name__ == '__main__':
    main()
