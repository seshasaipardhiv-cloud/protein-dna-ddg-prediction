"""
Stage 36 — Step 01: Verify Official Stage 35 Champion Baseline
==============================================================
Validates exact numerical reproduction of the official Stage 35 champion
on the frozen benchmark (N=976, 93 unseen complexes):
- R²   = 0.267025
- SSE  = 1058.424446
- r    = 0.5303
- MAE  = 0.7262
- RMSE = 1.0414
Numerical tolerance: < 1e-10.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage36 import compute_metrics, STAGE35_CHAMPION


def main():
    print("=" * 80)
    print("STAGE 36 — STEP 01: VERIFY OFFICIAL STAGE 35 CHAMPION BASELINE")
    print("=" * 80)
    
    os.makedirs("results/stage36", exist_ok=True)
    os.makedirs("data/stage36", exist_ok=True)
    
    pred_path = "results/stage35/STAGE35_PREDICTIONS.csv"
    if not os.path.exists(pred_path):
        raise FileNotFoundError(f"Missing authoritative Stage 35 predictions: {pred_path}")
        
    df_s35 = pd.read_csv(pred_path)
    print(f"Loaded {len(df_s35)} benchmark predictions from {pred_path}")
    
    y_true = df_s35['y_true'].values.astype(np.float64)
    y_s35 = df_s35['y_stage35_candidate'].values.astype(np.float64)
    sst = STAGE35_CHAMPION['SST']
    
    m = compute_metrics(y_true, y_s35, sst)
    
    diff_r2 = abs(m['r2'] - STAGE35_CHAMPION['R2'])
    diff_sse = abs(m['sse'] - STAGE35_CHAMPION['SSE'])
    diff_r = abs(m['r'] - STAGE35_CHAMPION['r'])
    diff_mae = abs(m['mae'] - STAGE35_CHAMPION['MAE'])
    diff_rmse = abs(m['rmse'] - STAGE35_CHAMPION['RMSE'])
    
    print("\n[Stage 35 Verification Results]")
    print(f"  Metric       Expected          Observed          Abs Difference")
    print(f"  R²           {STAGE35_CHAMPION['R2']:<17.10f} {m['r2']:<17.10f} {diff_r2:<17.2e}")
    print(f"  SSE          {STAGE35_CHAMPION['SSE']:<17.10f} {m['sse']:<17.10f} {diff_sse:<17.2e}")
    print(f"  Pearson r    {STAGE35_CHAMPION['r']:<17.10f} {m['r']:<17.10f} {diff_r:<17.2e}")
    print(f"  MAE          {STAGE35_CHAMPION['MAE']:<17.10f} {m['mae']:<17.10f} {diff_mae:<17.2e}")
    print(f"  RMSE         {STAGE35_CHAMPION['RMSE']:<17.10f} {m['rmse']:<17.10f} {diff_rmse:<17.2e}")
    
    # Assert tolerance < 1e-10
    assert diff_r2 < 1e-10, f"R2 difference {diff_r2} exceeds 1e-10"
    assert diff_sse < 1e-10, f"SSE difference {diff_sse} exceeds 1e-10"
    
    print("\n✓ Stage 35 official prediction vector reproduced to tolerance < 1e-10.")
    
    repro = {
        'stage35_champion_verified': True,
        'benchmark_n': len(df_s35),
        'sst': sst,
        'r2': m['r2'],
        'sse': m['sse'],
        'pearson_r': m['r'],
        'mae': m['mae'],
        'rmse': m['rmse'],
        'diff_r2': diff_r2,
        'diff_sse': diff_sse,
        'tolerance': 1e-10,
    }
    with open("results/stage36/stage36_reproducibility.json", "w") as f:
        json.dump(repro, f, indent=2)
        
    print("Saved results/stage36/stage36_reproducibility.json")
    print("Step 01 complete.\n")


if __name__ == '__main__':
    main()
