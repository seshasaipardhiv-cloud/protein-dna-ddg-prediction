"""
Stage 54 - Step 10: Conformal Calibration & Residual Prediction Intervals
Computes fold-isolated split-conformal calibration:
  - Nonconformity scores alpha_i = |e_i - mu(x_i)|
  - Conformal prediction intervals [mu_L(x), mu_U(x)] at 80% coverage
  - Conservative safe bound mu_safe(x)
Produces:
  - results/stage54/stage54_conformal_scores.csv
  - results/stage54/stage54_conformal_intervals.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR
from src.models.stage54.posterior import calibrate_conformal_intervals


def run_conformal_calibration(coverage=0.80):
    print("=" * 80)
    print("STAGE 54 - STEP 10: CONFORMAL CALIBRATION & RESIDUAL INTERVALS")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    feat_data = np.load(STAGE54_RESULTS_DIR / "stage54_features.npz", allow_pickle=True)
    e_tr = feat_data["e_tr"]
    folds_tr = feat_data["folds_tr"]

    ctx_data = np.load(STAGE54_RESULTS_DIR / "stage54_contextual_model.npz", allow_pickle=True)
    mu_ctx = ctx_data["mu_context"]

    unique_folds = np.unique(folds_tr)
    oof_mu_L = np.zeros(len(e_tr), dtype=np.float64)
    oof_mu_U = np.zeros(len(e_tr), dtype=np.float64)
    oof_mu_safe = np.zeros(len(e_tr), dtype=np.float64)
    oof_nonconformity = np.zeros(len(e_tr), dtype=np.float64)

    for f in unique_folds:
        val_idx = (folds_tr == f)
        tr_idx = ~val_idx

        # Use training fold predictions as calibration pool
        conf_res = calibrate_conformal_intervals(
            y_true_cal=e_tr[tr_idx],
            y_pred_cal=mu_ctx[tr_idx],
            mu_test=mu_ctx[val_idx],
            coverage=coverage
        )

        oof_mu_L[val_idx] = conf_res["mu_L"]
        oof_mu_U[val_idx] = conf_res["mu_U"]
        oof_mu_safe[val_idx] = conf_res["mu_safe"]
        oof_nonconformity[val_idx] = np.abs(e_tr[val_idx] - mu_ctx[val_idx])

    # Save scores CSV
    df_conf = pd.DataFrame({
        "e_true": e_tr,
        "mu_context": mu_ctx,
        "nonconformity": oof_nonconformity,
        "mu_L": oof_mu_L,
        "mu_U": oof_mu_U,
        "mu_safe": oof_mu_safe,
        "in_interval": (e_tr >= oof_mu_L) & (e_tr <= oof_mu_U),
        "fold": folds_tr
    })
    out_csv = STAGE54_RESULTS_DIR / "stage54_conformal_scores.csv"
    df_conf.to_csv(out_csv, index=False)

    out_npz = STAGE54_RESULTS_DIR / "stage54_conformal_intervals.npz"
    np.savez_compressed(
        out_npz,
        mu_L=oof_mu_L,
        mu_U=oof_mu_U,
        mu_safe=oof_mu_safe,
        nonconformity=oof_nonconformity
    )

    empirical_cov = float(np.mean(df_conf["in_interval"]))
    print(f"  [SAVED] {out_csv} ({len(df_conf)} rows)")
    print(f"  [SAVED] {out_npz}")
    print(f"  Target coverage:     {coverage*100:.1f}%")
    print(f"  Empirical coverage:  {empirical_cov*100:.2f}%")
    print(f"  Mean interval width: {np.mean(oof_mu_U - oof_mu_L):.4f}")
    print(f"  Active safe direction (mu_safe != 0): {int(np.sum(oof_mu_safe != 0))}/{len(e_tr)} ({np.mean(oof_mu_safe != 0)*100:.1f}%)")
    print("=" * 80)


if __name__ == "__main__":
    run_conformal_calibration()
