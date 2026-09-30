"""
Stage 26 - Step 00: Verify Current Working Champion (Stage 25)
==============================================================
Authoritatively audits:
  - Working Champion (Stage 25 Delivery):
      R² = 0.257947
      SSE = 1071.5330
      r = 0.5248
      MAE = 0.7308 kcal/mol
      RMSE = 1.0478 kcal/mol
  - Stage 21 Diagnostic Baseline (alpha=0.15):
      R² = 0.257009
      SSE = 1072.8873
  - Historical Baseline (Stage 14/15):
      R² = 0.249660
      SSE = 1083.5003
Saves results/stage26/stage26_champion_verification.json.
"""

import os
import sys
import json
import numpy as np

def compute_metrics(y_true, y_pred, sst=1444.0118):
    sse = float(np.sum((y_true - y_pred) ** 2))
    r2 = 1.0 - (sse / sst)
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-6 else 0.0
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {"r2": r2, "sse": sse, "r": r, "mae": mae, "rmse": rmse}

def main():
    print("=" * 80)
    print("STAGE 26 - STEP 00: VERIFY CURRENT WORKING CHAMPION (STAGE 25)")
    print("=" * 80)

    data_s25 = np.load("data/stage25/stage25_final_predictions.npz", allow_pickle=True)
    y_true = data_s25['y_true']
    y_champ_s14 = data_s25['y_champ_s14']
    y_s21_champ = data_s25['y_s21_champ']
    y_s25_champ = data_s25['y_delivered']

    m_hist = compute_metrics(y_true, y_champ_s14)
    m_s21 = compute_metrics(y_true, y_s21_champ)
    m_s25 = compute_metrics(y_true, y_s25_champ)

    print("Reference Metric Summary (N=976, SST=1444.0118):")
    print(f"  1. Historical S14/15 Champion   : R²={m_hist['r2']:.6f}, SSE={m_hist['sse']:.4f}, r={m_hist['r']:.4f}, MAE={m_hist['mae']:.4f}")
    print(f"  2. Stage 21 Baseline (α=0.15)   : R²={m_s21['r2']:.6f}, SSE={m_s21['sse']:.4f}, r={m_s21['r']:.4f}, MAE={m_s21['mae']:.4f}")
    print(f"  3. Working Champion (Stage 25)  : R²={m_s25['r2']:.6f}, SSE={m_s25['sse']:.4f}, r={m_s25['r']:.4f}, MAE={m_s25['mae']:.4f}")

    assert np.isclose(m_hist['r2'], 0.249660, atol=1e-4), f"Historical R² mismatch: {m_hist['r2']}"
    assert np.isclose(m_s21['r2'], 0.257009, atol=1e-4), f"S21 R² mismatch: {m_s21['r2']}"
    assert np.isclose(m_s25['r2'], 0.257947, atol=1e-4), f"Working Champion (S25) R² mismatch: {m_s25['r2']}"
    assert np.isclose(m_s25['sse'], 1071.5330, atol=1e-2), f"Working Champion (S25) SSE mismatch: {m_s25['sse']}"

    summary = {
        "historical_champion": m_hist,
        "stage21_baseline_015": m_s21,
        "working_champion_stage25": m_s25,
        "promotion_threshold": {
            "required_r2_greater_than": 0.257947,
            "required_sse_less_than": 1071.5330
        }
    }

    with open("results/stage26/stage26_champion_verification.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nStage 25 working champion successfully verified.")
    print("=" * 80)

if __name__ == "__main__":
    main()
