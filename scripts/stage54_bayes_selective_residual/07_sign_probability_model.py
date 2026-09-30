"""
Stage 54 - Step 07: Residual Sign Probability Model
Estimates calibrated probability P(e > 0 | x) and directional confidence score:
    S(x) = 2 * P(e > 0 | x) - 1  in [-1, +1]
Uses nested 5-fold PDB grouped CV.
Produces results/stage54/stage54_sign_probability.npz.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR
from src.models.stage54.posterior import fit_predict_sign_probability


def run_sign_probability_model():
    print("=" * 80)
    print("STAGE 54 - STEP 07: RESIDUAL SIGN PROBABILITY MODEL")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    feat_data = np.load(STAGE54_RESULTS_DIR / "stage54_features.npz", allow_pickle=True)
    X_tr = feat_data["X_tr"]
    e_tr = feat_data["e_tr"]
    folds_tr = feat_data["folds_tr"]

    unique_folds = np.unique(folds_tr)
    oof_p_pos = np.zeros(len(X_tr), dtype=np.float64)
    oof_S_x = np.zeros(len(X_tr), dtype=np.float64)

    for f in unique_folds:
        val_idx = (folds_tr == f)
        tr_idx = ~val_idx

        res = fit_predict_sign_probability(
            X_train=X_tr[tr_idx],
            e_train=e_tr[tr_idx],
            X_val=X_tr[val_idx],
            C_reg=0.5
        )

        oof_p_pos[val_idx] = res["p_positive"]
        oof_S_x[val_idx] = res["S_sign"]

    out_npz = STAGE54_RESULTS_DIR / "stage54_sign_probability.npz"
    np.savez_compressed(
        out_npz,
        p_positive=oof_p_pos,
        S_sign=oof_S_x
    )

    true_sign = (e_tr > 0).astype(int)
    acc = float(np.mean((oof_p_pos > 0.5) == true_sign))
    brier = float(np.mean((oof_p_pos - true_sign)**2))

    print(f"  [SAVED] {out_npz}")
    print(f"  Sign accuracy: {acc*100:.2f}% | Brier score: {brier:.4f}")
    print(f"  Mean S(x):     {np.mean(oof_S_x):+.4f} | Median |S(x)|: {np.median(np.abs(oof_S_x)):.4f}")
    print(f"  Mutations with |S(x)| > 0.20: {int(np.sum(np.abs(oof_S_x) > 0.20))}/{len(X_tr)} ({np.mean(np.abs(oof_S_x) > 0.20)*100:.1f}%)")
    print("=" * 80)


if __name__ == "__main__":
    run_sign_probability_model()
