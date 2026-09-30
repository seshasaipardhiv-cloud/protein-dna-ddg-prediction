"""
Stage 25 - Step 01: Verify Current Working Champion (Stage 21 alpha=0.15)
========================================================================
Authoritatively audits:
  - Working Champion (Stage 21 alpha=0.15):
      R² = 0.257009
      SSE = 1072.8873
      r = 0.5241
      MAE = 0.7252 kcal/mol
      RMSE = 1.0485 kcal/mol
  - Historical Baseline (Stage 14/15):
      R² = 0.249660
      SSE = 1083.5003
  - Stage 24 Candidate:
      R² = 0.254296
      SSE = 1076.8059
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
    print("STAGE 25 - STEP 01: VERIFY CURRENT WORKING CHAMPION")
    print("=" * 80)

    data_s21 = np.load("data/stage21/stage21_final_predictions.npz")
    data_s23 = np.load("data/stage23/stage23_final_predictions.npz")
    data_s24 = np.load("data/stage24/stage24_final_predictions.npz")

    y_true = data_s21['y_true']
    y_hist_champ = data_s21['y_champ']
    y_s21_champ_015 = data_s23['y_s21_champ']
    y_s24_cand = data_s24['y_cand_raw']

    m_hist = compute_metrics(y_true, y_hist_champ)
    m_s21_champ = compute_metrics(y_true, y_s21_champ_015)
    m_s24_cand = compute_metrics(y_true, y_s24_cand)

    print("Reference Metric Summary (N=976, SST=1444.0118):")
    print(f"  1. Historical S14/15 Champion   : R²={m_hist['r2']:.6f}, SSE={m_hist['sse']:.4f}, r={m_hist['r']:.4f}, MAE={m_hist['mae']:.4f}")
    print(f"  2. Working Champion (S21 α=0.15): R²={m_s21_champ['r2']:.6f}, SSE={m_s21_champ['sse']:.4f}, r={m_s21_champ['r']:.4f}, MAE={m_s21_champ['mae']:.4f}")
    print(f"  3. Stage 24 Candidate (E)       : R²={m_s24_cand['r2']:.6f}, SSE={m_s24_cand['sse']:.4f}, r={m_s24_cand['r']:.4f}, MAE={m_s24_cand['mae']:.4f}")

    # Exact threshold assertions
    assert np.isclose(m_hist['r2'], 0.249660, atol=1e-4), f"Historical R² mismatch: {m_hist['r2']}"
    assert np.isclose(m_s21_champ['r2'], 0.257009, atol=1e-4), f"Working Champion R² mismatch: {m_s21_champ['r2']}"
    assert np.isclose(m_s21_champ['sse'], 1072.8873, atol=1e-2), f"Working Champion SSE mismatch: {m_s21_champ['sse']}"
    assert np.isclose(m_s24_cand['r2'], 0.254296, atol=1e-4), f"S24 Candidate R² mismatch: {m_s24_cand['r2']}"

    summary = {
        "historical_champion": m_hist,
        "working_champion_s21_015": m_s21_champ,
        "stage24_candidate": m_s24_cand,
        "promotion_threshold": {
            "required_r2_greater_than": 0.257009,
            "required_sse_less_than": 1072.8873
        }
    }

    with open("results/stage25/stage25_champion_verification.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nCurrent working champion verified successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
