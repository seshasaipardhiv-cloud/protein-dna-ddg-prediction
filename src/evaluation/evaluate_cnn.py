"""
Evaluation and Metrics Engine for 3D CNN and Baseline Comparison.
Computes Pearson r, Spearman rho, MAE, RMSE, R^2 across all folds and subgroups.
"""

import numpy as np
from scipy import stats

def compute_metrics(y_true, y_pred):
    """
    Computes regression evaluation metrics between ground-truth and predictions.
    Returns: dict with Pearson_r, Spearman_rho, MAE, RMSE, R2
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if len(y_true) < 2:
        return {
            'Pearson_r': 0.0, 'Spearman_rho': 0.0,
            'MAE': 0.0, 'RMSE': 0.0, 'R2': 0.0
        }

    # Pearson r
    diff_true = y_true - np.mean(y_true)
    diff_pred = y_pred - np.mean(y_pred)
    denom = np.sqrt(np.sum(diff_true ** 2) * np.sum(diff_pred ** 2))
    if denom > 1e-12:
        r = float(np.sum(diff_true * diff_pred) / denom)
    else:
        r = 0.0

    # Spearman rho
    try:
        rho, _ = stats.spearmanr(y_true, y_pred)
        rho = float(rho) if not np.isnan(rho) else 0.0
    except:
        rho = 0.0

    # MAE
    mae = float(np.mean(np.abs(y_true - y_pred)))

    # RMSE
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    # R^2
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    ss_res = np.sum((y_true - y_pred) ** 2)
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 1e-12 else 0.0

    return {
        'Pearson_r': round(r, 4),
        'Spearman_rho': round(rho, 4),
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4),
        'R2': round(r2, 4)
    }

def evaluate_subgroups(df_oof):
    """
    Computes metrics across all records, forward mutations, and reverse pairs.
    df_oof: list of dicts or records with 'DeltaDeltaG', 'Predicted_DeltaDeltaG', 'Structure_State'
    """
    y_true = [float(r['DeltaDeltaG']) for r in df_oof]
    y_pred = [float(r['Predicted_DeltaDeltaG']) for r in df_oof]

    overall = compute_metrics(y_true, y_pred)
    overall['Cohort'] = 'All Records'
    overall['Count'] = len(df_oof)

    # Forward mutations
    fwd_records = [r for r in df_oof if r.get('Structure_State') == 'WT_CRYSTAL']
    if fwd_records:
        y_fwd_true = [float(r['DeltaDeltaG']) for r in fwd_records]
        y_fwd_pred = [float(r['Predicted_DeltaDeltaG']) for r in fwd_records]
        fwd_metrics = compute_metrics(y_fwd_true, y_fwd_pred)
    else:
        fwd_metrics = {'Pearson_r': 0.0, 'Spearman_rho': 0.0, 'MAE': 0.0, 'RMSE': 0.0, 'R2': 0.0}
    fwd_metrics['Cohort'] = 'Direct Forward (WT_CRYSTAL)'
    fwd_metrics['Count'] = len(fwd_records)

    # Reverse pairs
    rev_records = [r for r in df_oof if r.get('Structure_State') == 'WT_CRYSTAL_REVERSE_PAIR']
    if rev_records:
        y_rev_true = [float(r['DeltaDeltaG']) for r in rev_records]
        y_rev_pred = [float(r['Predicted_DeltaDeltaG']) for r in rev_records]
        rev_metrics = compute_metrics(y_rev_true, y_rev_pred)
    else:
        rev_metrics = {'Pearson_r': 0.0, 'Spearman_rho': 0.0, 'MAE': 0.0, 'RMSE': 0.0, 'R2': 0.0}
    rev_metrics['Cohort'] = 'Reverse Antisymmetric Pairs'
    rev_metrics['Count'] = len(rev_records)

    return [overall, fwd_metrics, rev_metrics]
