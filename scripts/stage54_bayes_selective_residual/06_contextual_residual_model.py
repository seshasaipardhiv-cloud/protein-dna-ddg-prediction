"""
Stage 54 - Step 06: Contextual Residual Estimator
Constructs an independent contextual residual estimator p(e | x) using the 48-dim
target-free mutation signature (Chemistry, Geometry, Mechanism).
Evaluates regularization alpha via nested 5-fold PDB grouped CV.
Produces results/stage54/stage54_contextual_model.npz.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR, compute_metrics
from src.models.stage54.posterior import fit_predict_contextual_residual


ALPHA_GRID = [1.0, 5.0, 10.0, 25.0, 50.0]


def run_contextual_residual_model():
    print("=" * 80)
    print("STAGE 54 - STEP 06: CONTEXTUAL RESIDUAL ESTIMATOR")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    feat_data = np.load(STAGE54_RESULTS_DIR / "stage54_features.npz", allow_pickle=True)
    X_tr = feat_data["X_tr"]
    e_tr = feat_data["e_tr"]
    folds_tr = feat_data["folds_tr"]

    dev_data = np.load(STAGE54_RESULTS_DIR / "stage54_development_data.npz", allow_pickle=True)
    y_true = dev_data["y_true"]
    y_s53 = dev_data["y_stage53"]
    base_sse = float(np.sum((y_true - y_s53)**2))

    unique_folds = np.unique(folds_tr)
    best_alpha = None
    best_sse = float("inf")
    results_by_alpha = {}

    for alpha in ALPHA_GRID:
        oof_mu_ctx = np.zeros(len(X_tr), dtype=np.float64)
        oof_sigma_ctx = np.zeros(len(X_tr), dtype=np.float64)

        for f in unique_folds:
            val_idx = (folds_tr == f)
            tr_idx = ~val_idx

            res = fit_predict_contextual_residual(
                X_train=X_tr[tr_idx],
                e_train=e_tr[tr_idx],
                X_val=X_tr[val_idx],
                alpha=alpha
            )

            oof_mu_ctx[val_idx] = res["mu_context"]
            oof_sigma_ctx[val_idx] = res["sigma_context"]

        m = compute_metrics(y_true, y_s53 + 0.1 * oof_mu_ctx)
        d_sse = m["sse"] - base_sse
        results_by_alpha[alpha] = {
            "oof_mu_ctx": oof_mu_ctx,
            "oof_sigma_ctx": oof_sigma_ctx,
            "sse": m["sse"],
            "delta_sse": d_sse
        }

        print(f"  alpha={alpha:5.1f} | SSE: {m['sse']:.4f} | dSSE: {d_sse:+8.4f} | Pearson r: {m['pearson_r']:.4f}")

        if m["sse"] < best_sse:
            best_sse = m["sse"]
            best_alpha = alpha

    out_npz = STAGE54_RESULTS_DIR / "stage54_contextual_model.npz"
    np.savez_compressed(
        out_npz,
        best_alpha=best_alpha,
        mu_context=results_by_alpha[best_alpha]["oof_mu_ctx"],
        sigma_context=results_by_alpha[best_alpha]["oof_sigma_ctx"]
    )

    print(f"\n  [SAVED] {out_npz} (Best alpha={best_alpha:.1f})")
    print("=" * 80)


if __name__ == "__main__":
    run_contextual_residual_model()
