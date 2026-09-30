"""
Stage 54 - Step 08: Residual Magnitude Model
Estimates expected absolute error magnitude:
    M(x) = E(|e| | x, sign)
and directional point residual estimate:
    mu_sign_mag(x) = S(x) * M(x)
Produces results/stage54/stage54_magnitude_model.npz.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR
from src.models.stage54.posterior import fit_predict_contextual_residual


def run_magnitude_model():
    print("=" * 80)
    print("STAGE 54 - STEP 08: RESIDUAL MAGNITUDE MODEL")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    feat_data = np.load(STAGE54_RESULTS_DIR / "stage54_features.npz", allow_pickle=True)
    X_tr = feat_data["X_tr"]
    e_tr = feat_data["e_tr"]
    folds_tr = feat_data["folds_tr"]

    sign_data = np.load(STAGE54_RESULTS_DIR / "stage54_sign_probability.npz", allow_pickle=True)
    S_sign = sign_data["S_sign"]

    abs_e_tr = np.abs(e_tr)
    unique_folds = np.unique(folds_tr)
    oof_M_x = np.zeros(len(X_tr), dtype=np.float64)

    for f in unique_folds:
        val_idx = (folds_tr == f)
        tr_idx = ~val_idx

        # Predict absolute error using robust Huber regression on features
        res = fit_predict_contextual_residual(
            X_train=X_tr[tr_idx],
            e_train=abs_e_tr[tr_idx],
            X_val=X_tr[val_idx],
            alpha=25.0
        )
        oof_M_x[val_idx] = np.maximum(1e-4, res["mu_context"])

    # Combine directional sign score with magnitude
    mu_sign_mag = S_sign * oof_M_x

    out_npz = STAGE54_RESULTS_DIR / "stage54_magnitude_model.npz"
    np.savez_compressed(
        out_npz,
        M_magnitude=oof_M_x,
        mu_sign_mag=mu_sign_mag
    )

    print(f"  [SAVED] {out_npz}")
    print(f"  Median M(x):          {np.median(oof_M_x):.4f}")
    print(f"  Mean mu_sign_mag(x):  {np.mean(mu_sign_mag):+.4f}")
    print(f"  Median |mu_sign_mag|: {np.median(np.abs(mu_sign_mag)):.4f}")
    print("=" * 80)


if __name__ == "__main__":
    run_magnitude_model()
