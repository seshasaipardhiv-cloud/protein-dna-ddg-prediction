"""
43_stage4_calibration.py
Section 24: Contact-Edge Probability Calibration Audit
Evaluates:
- Reliability curves for Edge Loss and Edge Gain predictions on development cohort.
- Bin-by-bin calibration gaps across 5 probability intervals: [0.0, 0.2), [0.2, 0.4), [0.4, 0.6), [0.6, 0.8), [0.8, 1.0]
- Expected Calibration Error (ECE): sum_b (N_b / N) * |p_bar_b - y_bar_b|
- Overall Brier Score: (1/N) * sum_i (p_i - y_i)^2
Outputs:
- results/structural/stage4_calibration.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
import joblib

def compute_calibration_table(y_true, y_prob, n_bins=5):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_assignments = np.digitize(y_prob, bins) - 1
    # clip edges
    bin_assignments = np.clip(bin_assignments, 0, n_bins - 1)

    records = []
    total_n = len(y_true)
    ece = 0.0

    for b in range(n_bins):
        mask = bin_assignments == b
        n_b = int(mask.sum())
        if n_b > 0:
            mean_pred = float(np.mean(y_prob[mask]))
            mean_obs = float(np.mean(y_true[mask]))
            gap = abs(mean_pred - mean_obs)
            ece += (n_b / total_n) * gap
        else:
            mean_pred = (bins[b] + bins[b+1]) / 2.0
            mean_obs = np.nan
            gap = np.nan

        records.append({
            'bin_index': b,
            'bin_range': f"[{bins[b]:.1f}, {bins[b+1]:.1f})",
            'n_samples': n_b,
            'mean_predicted_prob': mean_pred,
            'empirical_frequency': mean_obs,
            'calibration_gap': gap
        })

    brier = float(brier_score_loss(y_true, y_prob))
    return pd.DataFrame(records), ece, brier

def main():
    print("=" * 70)
    print("STAGE 4 - SCRIPT 43: CONTACT-EDGE MODEL CALIBRATION AUDIT")
    print("=" * 70)

    dataset_path = Path("data/structural/contact_edges_dataset.parquet")
    model_path = Path("artifacts/structural/stage4_best_model/contact_edge_model.joblib")

    if not dataset_path.exists() or not model_path.exists():
        print(f"[ERROR] Required files not found.")
        sys.exit(1)

    df = pd.read_parquet(dataset_path)
    checkpoint = joblib.load(model_path)
    models = checkpoint['models']
    scaler_loss = checkpoint['scaler_loss']
    scaler_gain = checkpoint['scaler_gain']
    features = checkpoint['features']

    dev_mask = df['split_partition'] == 'development_experimental_dev'

    all_calib_rows = []

    # 1. Edge Loss Calibration
    print("\n--- Auditing Edge Loss Calibration ---")
    df_loss_dev = df[dev_mask & (df['INPUT_edge_wt_is_contact'] == 1)].copy()
    X_loss = scaler_loss.transform(df_loss_dev[features].fillna(0).values)
    y_loss = df_loss_dev['TARGET_edge_is_lost'].values
    p_loss = models['edge_loss_model'].predict_proba(X_loss)[:, 1]

    table_loss, ece_loss, brier_loss = compute_calibration_table(y_loss, p_loss)
    table_loss['task'] = 'Edge_Loss_P(LOST)'
    table_loss['ece'] = ece_loss
    table_loss['brier_score'] = brier_loss
    all_calib_rows.append(table_loss)

    print(f"Edge Loss: ECE = {ece_loss:.4f}, Brier Score = {brier_loss:.4f}")
    print(table_loss[['bin_range', 'n_samples', 'mean_predicted_prob', 'empirical_frequency', 'calibration_gap']].to_string(index=False))

    # 2. Edge Gain Calibration
    print("\n--- Auditing Edge Gain Calibration ---")
    df_gain_dev = df[dev_mask & (df['INPUT_edge_wt_is_contact'] == 0)].copy()
    X_gain = scaler_gain.transform(df_gain_dev[features].fillna(0).values)
    y_gain = df_gain_dev['TARGET_edge_is_gained'].values
    p_gain = models['edge_gain_model'].predict_proba(X_gain)[:, 1]

    table_gain, ece_gain, brier_gain = compute_calibration_table(y_gain, p_gain)
    table_gain['task'] = 'Edge_Gain_P(GAINED)'
    table_gain['ece'] = ece_gain
    table_gain['brier_score'] = brier_gain
    all_calib_rows.append(table_gain)

    print(f"\nEdge Gain: ECE = {ece_gain:.4f}, Brier Score = {brier_gain:.4f}")
    print(table_gain[['bin_range', 'n_samples', 'mean_predicted_prob', 'empirical_frequency', 'calibration_gap']].to_string(index=False))

    df_out = pd.concat(all_calib_rows, ignore_index=True)
    out_csv = Path("results/structural/stage4_calibration.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Saved calibration metrics to {out_csv}")

if __name__ == "__main__":
    main()
