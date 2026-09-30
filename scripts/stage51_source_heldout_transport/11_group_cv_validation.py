"""
Stage 51 - Step 11: Outer Group-CV Validation
Runs 5-fold group-CV on the development pool to confirm LOSO findings hold
under a different CV design (complex-grouped folds, not source-grouped).

This is a secondary validation — selection has already been made in Step 09.
The purpose is to ensure robustness of the LOSO findings.

Outputs:
  - results/stage51/stage51_group_cv_summary.csv
  - results/stage51/stage51_group_cv.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import HuberRegressor
from sklearn.isotonic import IsotonicRegression

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage51 import STAGE51_RESULTS_DIR, compute_dev_r2

N_OUTER_FOLDS = 5


def apply_candidate_simple(winner_type, winner_params, y41_ho, c_ho,
                            c_tr_fold, e41_tr_fold):
    """Apply candidate transport (simplified, no isotonic refitting per fold)."""
    if winner_type in ("sign_only", "conservative_sign"):
        beta = winner_params.get("beta", 0.10)
        return y41_ho + beta * np.sign(c_ho)
    elif winner_type == "clipped_linear":
        beta = winner_params.get("beta", 0.10)
        clip_val = winner_params.get("clip_val", 1.0)
        return y41_ho + np.clip(beta * c_ho, -clip_val, clip_val)
    elif winner_type in ("median_amplitude", "huber_regression"):
        beta = winner_params.get("beta", 0.0)
        return y41_ho + beta * c_ho
    elif winner_type == "rank_normalized":
        gamma = winner_params.get("gamma", 0.30)
        sorted_abs = np.sort(np.abs(c_tr_fold))
        N_tr = len(sorted_abs)
        rank_ho = np.array([np.searchsorted(sorted_abs, x) / N_tr for x in np.abs(c_ho)])
        return y41_ho + gamma * rank_ho * np.sign(c_ho)
    elif winner_type == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(c_tr_fold, e41_tr_fold)
        return y41_ho + iso.predict(c_ho)
    else:
        return y41_ho.copy()


def run_group_cv():
    print("=" * 80)
    print("STAGE 51 - STEP 11: OUTER GROUP-CV VALIDATION")
    print("=" * 80)

    STAGE51_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load selection
    with open(STAGE51_RESULTS_DIR / "stage51_candidate_selection.json") as f:
        selection = json.load(f)

    decision = selection["decision"]
    winner_params = selection.get("full_fit_params", {}) or {}
    winner_type   = winner_params.get("type", "none")
    winner_id     = selection["winner_candidate_id"]

    # Load data
    feat_data = np.load(STAGE51_RESULTS_DIR / "stage51_contact_features.npz", allow_pickle=True)
    X_tr_A   = feat_data["X_tr_A"].astype(np.float64)
    e41_tr   = feat_data["e41_tr"].astype(np.float64)
    y_s41_tr = feat_data["y_s41_tr"].astype(np.float64)
    cids_tr  = feat_data["cids_tr"]
    c_tr     = X_tr_A[:, 0]
    y_true_tr = y_s41_tr + e41_tr

    gkf = GroupKFold(n_splits=N_OUTER_FOLDS)
    fold_records = []

    for fold_i, (tr_idx, ho_idx) in enumerate(gkf.split(X_tr_A, e41_tr, groups=cids_tr)):
        y41_ho  = y_s41_tr[ho_idx]
        e41_ho  = e41_tr[ho_idx]
        c_ho    = c_tr[ho_idx]
        y_true  = y_true_tr[ho_idx]
        c_tr_fold = c_tr[tr_idx]
        e41_tr_fold = e41_tr[tr_idx]

        sse_s41 = float(np.sum(e41_ho ** 2))
        sst_ho  = float(np.sum((y_true - np.mean(y_true)) ** 2))

        if decision == "PROCEED" and winner_type != "none":
            y_pred = apply_candidate_simple(
                winner_type, winner_params, y41_ho, c_ho, c_tr_fold, e41_tr_fold
            )
        else:
            y_pred = y41_ho.copy()

        sse_s51 = float(np.sum((y_true - y_pred) ** 2))
        r2_ho   = float(1.0 - sse_s51 / sst_ho) if sst_ho > 1e-8 else 0.0
        delta   = sse_s51 - sse_s41

        fold_records.append({
            "fold": fold_i,
            "n_mutations": len(ho_idx),
            "n_complexes": len(np.unique(cids_tr[ho_idx])),
            "sse_stage41": sse_s41,
            "sse_stage51": sse_s51,
            "delta_sse": delta,
            "r2_ho": r2_ho,
            "improves": delta < 0.0
        })

        print(f"  Fold {fold_i}: SSE_s41={sse_s41:.4f}, SSE_s51={sse_s51:.4f}, "
              f"delta={delta:+.4f}, R2={r2_ho:.4f}")

    df_cv = pd.DataFrame(fold_records)
    out_csv = STAGE51_RESULTS_DIR / "stage51_group_cv_summary.csv"
    df_cv.to_csv(out_csv, index=False)

    mean_delta = float(df_cv["delta_sse"].mean())
    frac_imp   = float((df_cv["delta_sse"] < 0).mean())

    cv_result = {
        "winner_candidate_id": winner_id,
        "decision": decision,
        "n_outer_folds": N_OUTER_FOLDS,
        "mean_delta_sse_vs_s41": mean_delta,
        "frac_folds_improved": frac_imp,
        "consistent_with_loso": frac_imp > 0.5 and mean_delta < 0,
        "mean_r2_ho": float(df_cv["r2_ho"].mean())
    }

    out_json = STAGE51_RESULTS_DIR / "stage51_group_cv.json"
    with open(out_json, "w") as f:
        json.dump(cv_result, f, indent=2)

    print(f"\n  Mean delta SSE vs Stage41: {mean_delta:+.4f}")
    print(f"  Fraction of folds improved: {frac_imp:.3f}")
    print(f"  Consistent with LOSO: {cv_result['consistent_with_loso']}")
    print(f"\n[OK] Group-CV summary saved to: {out_csv}")
    print(f"[OK] CV result saved to: {out_json}")
    print("=" * 80)
    return cv_result


if __name__ == "__main__":
    run_group_cv()
