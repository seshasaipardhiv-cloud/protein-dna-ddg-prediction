"""
Stage 14 - Step 08: Energy Direction Diagnostics & Calibration
==============================================================
Per Stage 14 Sections 23-24:
  - Energy direction analysis: sign(Delta E) vs sign(DeltaDelta G)
  - Magnitude correlation, slope, and sign agreement rate
  - Empirical calibration: y_hat = a + b * Delta E fitted strictly on training OOF
  
  Outputs:
    results/stage14/stage14_energy_calibration.csv
    results/stage14/energy_direction_diagnostics.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, HuberRegressor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 14 - STEP 08: ENERGY DIRECTION & CALIBRATION")
    print("=" * 80)

    thermo_path = "results/stage14/thermodynamic_perturbations.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"

    df_th = pd.read_parquet(thermo_path).set_index('mutation_id')
    df_bm = pd.read_parquet(bm_path)
    df_tr = pd.read_parquet(tr_path)

    y_tr = df_tr['normalized_ddg_median'].values
    y_bm = df_bm['normalized_ddg_median'].values

    dE_tr = np.array([df_th.loc[m]['delta_E_total'] for m in df_tr['mutation_id']])
    dE_bm = np.array([df_th.loc[m]['delta_E_total'] for m in df_bm['mutation_id']])

    # Sign agreement
    sign_agree_tr = float(np.mean(np.sign(dE_tr) == np.sign(y_tr)) * 100)
    sign_agree_bm = float(np.mean(np.sign(dE_bm) == np.sign(y_bm)) * 100)

    # Magnitude correlation
    corr_tr = float(np.corrcoef(dE_tr, y_tr)[0, 1])
    corr_bm = float(np.corrcoef(dE_bm, y_bm)[0, 1])

    # Fit calibration line on training set only
    reg = HuberRegressor()
    reg.fit(dE_tr.reshape(-1, 1), y_tr)
    a = float(reg.intercept_)
    b = float(reg.coef_[0])

    cal_pred_bm = a + b * dE_bm
    sse_cal_bm = float(np.sum((y_bm - cal_pred_bm) ** 2))
    sst_bm = float(np.sum((y_bm - np.mean(y_bm)) ** 2))
    r2_cal_bm = 1.0 - (sse_cal_bm / sst_bm)

    print(f"\nEnergy Direction Diagnostics:")
    print(f"  Train Sign Agreement:     {sign_agree_tr:.1f}% | Correlation: {corr_tr:.4f}")
    print(f"  Benchmark Sign Agreement: {sign_agree_bm:.1f}% | Correlation: {corr_bm:.4f}")
    print(f"\nEmpirical Calibration (y_hat = {a:.4f} + {b:.4f} * Delta E):")
    print(f"  Benchmark R²: {r2_cal_bm:.4f}")

    diagnostics = {
        "sign_agreement_pct": round(sign_agree_bm, 2),
        "correlation_delta_E_target": round(corr_bm, 4),
        "calibration_intercept_a": round(a, 4),
        "calibration_slope_b": round(b, 4),
        "calibration_bench_r2": round(r2_cal_bm, 4),
    }

    out_json = "results/stage14/energy_direction_diagnostics.json"
    with open(out_json, 'w') as f:
        json.dump(diagnostics, f, indent=2)

    df_cal = pd.DataFrame({
        'mutation_id': df_bm['mutation_id'],
        'y_true': y_bm,
        'delta_E_total': dE_bm,
        'calibrated_energy_pred': cal_pred_bm,
    })
    out_csv = "results/stage14/stage14_energy_calibration.csv"
    df_cal.to_csv(out_csv, index=False)

    print(f"Saved to:\n  {out_json}\n  {out_csv}")
    print("=" * 80)
    print("STAGE 14 - STEP 08 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
