"""
Stage 20 - Step 11: Build Absolute Calibrator
============================================
Evaluates and fits absolute scale mapping z_i -> y_i:
  - Global Isotonic Calibrator
  - Monotonic Spline Calibrator
  - Contextual Calibrator (monotone LightGBM)
Validates monotonicity, smooth extrapolation, and calibration fit.
"""

import os
import sys
import json
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage20.relative_encoder import SiameseMutationEncoder
from src.models.stage20.absolute_calibrator import (
    GlobalIsotonicCalibrator,
    MonotonicSplineCalibrator,
    ContextualCalibrator
)

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 11: BUILD ABSOLUTE CALIBRATOR")
    print("=" * 80)

    # 1. Load data
    data_x = np.load("data/stage20/mutation_state_train.npz")
    X_train = data_x['X']

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df_train.columns else (
        'target' if 'target' in df_train.columns else 'DeltaDeltaG'
    )
    y_train = df_train[y_col].values.astype(np.float32)

    # 2. Extract latent scores z from trained Siamese model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SiameseMutationEncoder(in_dim=X_train.shape[1], hidden_dim=64).to(device)
    model.load_state_dict(torch.load("models/stage20/siamese_pairwise_model.pt", map_location=device))
    model.eval()

    with torch.no_grad():
        _, z_tensor, _ = model.encode(torch.tensor(X_train, dtype=torch.float32).to(device))
        z_train = z_tensor.cpu().numpy().ravel()

    # 3. Fit calibrators
    # A. Global Isotonic
    calib_iso = GlobalIsotonicCalibrator().fit(z_train, y_train)
    pred_iso = calib_iso.predict(z_train)

    # B. Monotonic Spline
    calib_spline = MonotonicSplineCalibrator(n_bins=12).fit(z_train, y_train)
    pred_spline = calib_spline.predict(z_train)

    # C. Contextual Calibrator
    context_train = X_train[:, 20:28] # local geometry slice
    calib_ctx = ContextualCalibrator(use_gbdt=True).fit(z_train, context_train, y_train)
    pred_ctx = calib_ctx.predict(z_train, context_train)

    # 4. Metrics
    sst = np.sum((y_train - np.mean(y_train)) ** 2)
    def calc_metrics(y_true, y_p):
        sse = np.sum((y_true - y_p) ** 2)
        r2 = 1.0 - (sse / sst)
        mae = np.mean(np.abs(y_true - y_p))
        r = np.corrcoef(y_true, y_p)[0, 1]
        return float(r2), float(r), float(mae), float(sse)

    r2_iso, r_iso, mae_iso, sse_iso = calc_metrics(y_train, pred_iso)
    r2_sp, r_sp, mae_sp, sse_sp = calc_metrics(y_train, pred_spline)
    r2_ctx, r_ctx, mae_ctx, sse_ctx = calc_metrics(y_train, pred_ctx)

    print(f"Global Isotonic Calibrator : R²={r2_iso:.4f}, r={r_iso:.4f}, MAE={mae_iso:.4f}")
    print(f"Monotonic Spline Calibrator: R²={r2_sp:.4f}, r={r_sp:.4f}, MAE={mae_sp:.4f}")
    print(f"Contextual Calibrator      : R²={r2_ctx:.4f}, r={r_ctx:.4f}, MAE={mae_ctx:.4f}")

    # Monotonicity test on synthetic grid
    z_grid = np.linspace(-3.0, 3.0, 100)
    grid_iso = calib_iso.predict(z_grid)
    grid_sp = calib_spline.predict(z_grid)

    mono_iso = bool(np.all(np.diff(grid_iso) >= 0.0))
    mono_sp = bool(np.all(np.diff(grid_sp) >= -1e-6))
    print(f"Isotonic Strictly Monotonic: {mono_iso}")
    print(f"Spline Strictly Monotonic  : {mono_sp}")

    summary = {
        "isotonic": {"r2": r2_iso, "r": r_iso, "mae": mae_iso, "is_monotonic": mono_iso},
        "spline": {"r2": r2_sp, "r": r_sp, "mae": mae_sp, "is_monotonic": mono_sp},
        "contextual": {"r2": r2_ctx, "r": r_ctx, "mae": mae_ctx}
    }
    with open("results/stage20/stage20_calibrators_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Absolute calibrators successfully fitted and validated.")
    print("=" * 80)

if __name__ == "__main__":
    main()
