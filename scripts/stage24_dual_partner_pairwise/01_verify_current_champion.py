"""
Stage 24 - Step 01: Verify Current Champion & Baseline References
==================================================================
Authoritatively audits:
  - Historical Baseline (Stage 14/15): R² = 0.249660, SSE = 1083.5003
  - Stage 21 Frozen Baseline (alpha=0.05): R² = 0.254228, SSE = 1076.9041
  - Current Working Champion (Stage 21 alpha=0.15): R² = 0.257009, SSE = 1072.8873
  - Stage 23 OOF Candidate (alpha=0.079081): R² = 0.255910, SSE = 1074.4744
"""

import os
import sys
import json
import numpy as np

def compute_metrics(y_true, y_pred, sst=1444.0118):
    sse = float(np.sum((y_true - y_pred) ** 2))
    r2 = 1.0 - (sse / sst)
    r = float(np.corrcoef(y_true, y_pred)[0, 1])
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {"r2": r2, "sse": sse, "r": r, "mae": mae, "rmse": rmse}

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 01: VERIFY CURRENT CHAMPION & BASELINE REFERENCES")
    print("=" * 80)

    # 1. Load data
    data_s21 = np.load("data/stage21/stage21_final_predictions.npz")
    data_s23 = np.load("data/stage23/stage23_final_predictions.npz")

    y_true = data_s21['y_true']
    y_hist_champ = data_s21['y_champ']
    y_s21_base = data_s21['y_cand_raw']
    y_s21_champ_015 = data_s23['y_s21_champ']
    y_s23_cand = data_s23['y_cand_raw']

    m_hist = compute_metrics(y_true, y_hist_champ)
    m_s21_base = compute_metrics(y_true, y_s21_base)
    m_s21_champ = compute_metrics(y_true, y_s21_champ_015)
    m_s23_cand = compute_metrics(y_true, y_s23_cand)

    print("Reference Metric Summary (N=976, SST=1444.0118):")
    print(f"  1. Historical S14/15 Champion   : R²={m_hist['r2']:.6f}, SSE={m_hist['sse']:.4f}, r={m_hist['r']:.4f}, MAE={m_hist['mae']:.4f}")
    print(f"  2. Stage 21 Baseline (α=0.05)   : R²={m_s21_base['r2']:.6f}, SSE={m_s21_base['sse']:.4f}, r={m_s21_base['r']:.4f}, MAE={m_s21_base['mae']:.4f}")
    print(f"  3. Working Champion (S21 α=0.15): R²={m_s21_champ['r2']:.6f}, SSE={m_s21_champ['sse']:.4f}, r={m_s21_champ['r']:.4f}, MAE={m_s21_champ['mae']:.4f}")
    print(f"  4. Stage 23 Candidate (α=0.0791): R²={m_s23_cand['r2']:.6f}, SSE={m_s23_cand['sse']:.4f}, r={m_s23_cand['r']:.4f}, MAE={m_s23_cand['mae']:.4f}")

    # Invariant assertions
    assert np.isclose(m_hist['r2'], 0.249660, atol=1e-4), f"Historical R² mismatch: {m_hist['r2']}"
    assert np.isclose(m_s21_base['r2'], 0.254228, atol=1e-4), f"S21 Baseline R² mismatch: {m_s21_base['r2']}"
    assert np.isclose(m_s21_champ['r2'], 0.257009, atol=1e-4), f"Working Champion R² mismatch: {m_s21_champ['r2']}"
    assert np.isclose(m_s23_cand['r2'], 0.255910, atol=1e-4), f"S23 Candidate R² mismatch: {m_s23_cand['r2']}"

    summary = {
        "historical_champion": m_hist,
        "stage21_baseline_005": m_s21_base,
        "working_champion_s21_015": m_s21_champ,
        "stage23_candidate_0079": m_s23_cand,
        "promotion_threshold": {
            "required_r2_greater_than": 0.257009,
            "required_sse_less_than": 1072.8873
        }
    }

    with open("results/stage24/stage24_champion_verification.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Current working champion verified successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
