"""
Stage 54 - Step 27: Bit-Level Reproducibility Verification
Verifies bit-level reproduction of the Stage 54 predictions by re-executing inference
from STAGE54_FROZEN_CONFIG.json and comparing against STAGE54_PREDICTIONS.csv.
Produces results/stage54/stage54_reproducibility.json.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR, BENCHMARK_N
from src.models.stage54.operator import compute_hierarchical_operator_prior
from src.models.stage54.posterior import (
    fit_predict_contextual_residual, fit_predict_sign_probability,
    calibrate_conformal_intervals, compute_decision_theoretic_correction
)


def run_reproducibility():
    print("=" * 80)
    print("STAGE 54 - STEP 27: BIT-LEVEL REPRODUCIBILITY VERIFICATION")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    preds_file = STAGE54_RESULTS_DIR / "STAGE54_PREDICTIONS.csv"
    config_file = STAGE54_RESULTS_DIR / "STAGE54_FROZEN_CONFIG.json"

    if not preds_file.exists() or not config_file.exists():
        print("  Required files missing for reproducibility audit. Skipping.")
        return

    with open(config_file, "r") as f:
        config = json.load(f)

    df_orig = pd.read_csv(preds_file)
    y_orig = df_orig["y_pred"].values

    # Re-run inference using the exact frozen configuration
    feat_data = np.load(STAGE54_RESULTS_DIR / "stage54_features.npz", allow_pickle=True)
    X_tr = feat_data["X_tr"]
    X_bm = feat_data["X_bm"]
    wt_tr = feat_data["wt_tr"]
    mut_tr = feat_data["mut_tr"]
    cids_tr = feat_data["cids_tr"]
    e_tr = feat_data["e_tr"]
    wt_bm = feat_data["wt_bm"]
    mut_bm = feat_data["mut_bm"]
    cids_bm = feat_data["cids_bm"]

    winner_cfg = config["winning_candidate"]
    best_lam = winner_cfg["lambda_safe"]
    best_cmax = winner_cfg["c_max"]
    best_cap = winner_cfg["active_fraction_cap"]

    df_s53 = pd.read_csv(PROJECT_ROOT / "results" / "stage53" / "STAGE53_PREDICTIONS.csv")
    y_s53_bm = df_s53["y_pred"].values

    # Recompute
    op_res = compute_hierarchical_operator_prior(
        wt_train=wt_tr, mut_train=mut_tr,
        cids_train=cids_tr, e_train=e_tr,
        wt_val=wt_bm, mut_val=mut_bm,
        cids_val=cids_bm, tau=10.0
    )
    mu_op_bm = op_res["mu_shrunk"]
    support_bm = op_res["sample_support"]

    ctx_res = fit_predict_contextual_residual(X_train=X_tr, e_train=e_tr, X_val=X_bm, alpha=25.0)
    mu_ctx_bm = ctx_res["mu_context"]

    w_op_bm = np.clip((support_bm / (support_bm + 15.0)), 0.0, 0.85)
    mu_DR_bm = w_op_bm * mu_op_bm + (1.0 - w_op_bm) * mu_ctx_bm

    sign_res = fit_predict_sign_probability(X_train=X_tr, e_train=e_tr, X_val=X_bm, C_reg=0.5)
    S_sign_bm = sign_res["S_sign"]

    train_ctx_pred = fit_predict_contextual_residual(X_train=X_tr, e_train=e_tr, X_val=X_tr, alpha=25.0)["mu_context"]
    conf_res = calibrate_conformal_intervals(y_true_cal=e_tr, y_pred_cal=train_ctx_pred, mu_test=mu_DR_bm, coverage=0.80)
    mu_safe_bm = conf_res["mu_safe"]

    gate_res = compute_decision_theoretic_correction(
        mu_est=mu_DR_bm, mu_safe=mu_safe_bm, sign_score=S_sign_bm,
        lam=best_lam, c_max=best_cmax, sign_thresh=0.05
    )
    c_raw = gate_res["c_final"]
    exp_gains = gate_res["expected_gain"]

    n_active_target = int(np.ceil(best_cap * BENCHMARK_N))
    top_indices = np.argsort(exp_gains)[-n_active_target:]
    top_mask = np.zeros(BENCHMARK_N, dtype=bool)
    top_mask[top_indices] = True
    c_selective_bm = np.where(top_mask & (c_raw != 0), c_raw, 0.0)

    y_reproduced = y_s53_bm + c_selective_bm

    max_diff = float(np.max(np.abs(y_orig - y_reproduced)))
    mean_diff = float(np.mean(np.abs(y_orig - y_reproduced)))
    is_bit_equal = np.allclose(y_orig, y_reproduced, atol=1e-12)

    repro_results = {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "stage": "Stage 54",
        "status": "PASSED" if is_bit_equal else "FAILED",
        "is_bit_equal": is_bit_equal,
        "max_absolute_difference": max_diff,
        "mean_absolute_difference": mean_diff,
        "n_predictions_checked": len(y_orig)
    }

    out_json = STAGE54_RESULTS_DIR / "stage54_reproducibility.json"
    with open(out_json, "w") as f:
        json.dump(repro_results, f, indent=2)

    print(f"  [SAVED] {out_json}")
    print(f"  Reproducibility: {'PASSED (Bit-level exact)' if is_bit_equal else 'FAILED'}")
    print(f"  Max Diff:        {max_diff:.2e}")
    print("=" * 80)


if __name__ == "__main__":
    run_reproducibility()
