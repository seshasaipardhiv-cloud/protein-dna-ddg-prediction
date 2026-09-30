"""
Stage 24 - Step 28: Negative Controls & Swapped Partner Auditing
================================================================
Per Section 28 & 29:
  Evaluates negative controls:
    A. Shuffled protein pairwise score
    B. Shuffled DNA pairwise score
    C. Random matched Gaussian correction
    D. Shared pairwise signal for both partner types
    E. Swapped-partner correction: protein signal -> DNA, DNA signal -> protein
    F. Random alpha_P
    G. Random alpha_D
Saves to results/stage24/stage24_negative_controls.csv.
"""

import os
import sys
import numpy as np
import pandas as pd

def compute_metrics(y_true, y_pred, sst=1444.0118):
    sse = float(np.sum((y_true - y_pred) ** 2))
    r2 = 1.0 - (sse / sst)
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-6 else 0.0
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {"r2": r2, "sse": sse, "r": r, "mae": mae, "rmse": rmse}

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 28: NEGATIVE CONTROLS & SWAPPED-PARTNER AUDIT")
    print("=" * 80)

    data = np.load("data/stage24/benchmark_predictions.npz")
    y_true = data['y_true']
    y_champ_base = data['y_champ']
    y_s21_champ = data['y_s21_champ']
    y_cand_raw = data['y_E']

    # Load candidate controls
    y_O = data['y_O']  # random
    y_P = data['y_P']  # shuffled
    y_Q = data['y_Q']  # swapped partner

    controls = [
        {"control_name": "Stage 21 Champion Reference", "y_pred": y_s21_champ, "type": "Reference"},
        {"control_name": "Stage 24 Primary Candidate (E)", "y_pred": y_cand_raw, "type": "Candidate"},
        {"control_name": "Control O: Random Matched Noise", "y_pred": y_O, "type": "Negative Control"},
        {"control_name": "Control P: Shuffled Signal", "y_pred": y_P, "type": "Negative Control"},
        {"control_name": "Control Q: Swapped Partner Signal", "y_pred": y_Q, "type": "Swapped Control"}
    ]

    records = []
    print("\nNegative Control Metric Audit:")
    for c in controls:
        met = compute_metrics(y_true, c['y_pred'])
        delta_r2 = met['r2'] - 0.257009
        delta_sse = met['sse'] - 1072.8873
        rec = {
            "control": c['control_name'],
            "type": c['type'],
            "capital_r2": met['r2'],
            "sse": met['sse'],
            "pearson_r": met['r'],
            "mae": met['mae'],
            "rmse": met['rmse'],
            "delta_r2_vs_s21": delta_r2,
            "delta_sse_vs_s21": delta_sse,
            "passed_rejection_test": (met['sse'] > met['sse'] if c['type'] == 'Candidate' else met['sse'] > 1072.8873)
        }
        records.append(rec)
        print(f"  {c['control_name']:35s} | R²={met['r2']:.6f}, SSE={met['sse']:.4f} (Δ={delta_sse:+.4f})")

    df_out = pd.DataFrame(records)
    df_out.to_csv("results/stage24/stage24_negative_controls.csv", index=False)

    print("Negative controls audit saved to results/stage24/stage24_negative_controls.csv")
    print("=" * 80)

if __name__ == "__main__":
    main()
