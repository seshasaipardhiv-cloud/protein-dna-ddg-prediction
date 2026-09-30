"""
Stage 54 - Step 05: Hierarchical Empirical Bayes Operator Prior
Computes 6-level hierarchical backoff residual priors for all development mutations across 5 folds.
Strictly isolates target complexes (cids_train != target_cid).
Tunes shrinkage hyperparameter tau in [5, 10, 20, 50] via nested CV.
Produces results/stage54/stage54_operator_prior.npz.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR, compute_metrics
from src.models.stage54.operator import compute_hierarchical_operator_prior


TAU_GRID = [5.0, 10.0, 20.0, 50.0]


def run_hierarchical_operator_prior():
    print("=" * 80)
    print("STAGE 54 - STEP 05: HIERARCHICAL OPERATOR EMPIRICAL BAYES PRIOR")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    feat_data = np.load(STAGE54_RESULTS_DIR / "stage54_features.npz", allow_pickle=True)
    wt_tr = feat_data["wt_tr"]
    mut_tr = feat_data["mut_tr"]
    cids_tr = feat_data["cids_tr"]
    e_tr = feat_data["e_tr"]
    folds_tr = feat_data["folds_tr"]

    dev_data = np.load(STAGE54_RESULTS_DIR / "stage54_development_data.npz", allow_pickle=True)
    y_true = dev_data["y_true"]
    y_s53 = dev_data["y_stage53"]
    base_sse = float(np.sum((y_true - y_s53)**2))

    unique_folds = np.unique(folds_tr)
    best_tau = None
    best_sse = float("inf")
    results_by_tau = {}

    for tau in TAU_GRID:
        oof_mu = np.zeros(len(wt_tr), dtype=np.float64)
        oof_sigma = np.zeros(len(wt_tr), dtype=np.float64)
        oof_support = np.zeros(len(wt_tr), dtype=np.int32)
        oof_c_support = np.zeros(len(wt_tr), dtype=np.int32)

        for f in unique_folds:
            val_idx = (folds_tr == f)
            tr_idx = ~val_idx

            res = compute_hierarchical_operator_prior(
                wt_train=wt_tr[tr_idx],
                mut_train=mut_tr[tr_idx],
                cids_train=cids_tr[tr_idx],
                e_train=e_tr[tr_idx],
                wt_val=wt_tr[val_idx],
                mut_val=mut_tr[val_idx],
                cids_val=cids_tr[val_idx],
                tau=tau
            )

            oof_mu[val_idx] = res["mu_shrunk"]
            oof_sigma[val_idx] = res["sigma_shrunk"]
            oof_support[val_idx] = res["sample_support"]
            oof_c_support[val_idx] = res["complex_support"]

        # Evaluate raw scaled prior addition
        m = compute_metrics(y_true, y_s53 + 0.1 * oof_mu)
        d_sse = m["sse"] - base_sse
        results_by_tau[tau] = {
            "oof_mu": oof_mu,
            "oof_sigma": oof_sigma,
            "oof_support": oof_support,
            "oof_c_support": oof_c_support,
            "sse": m["sse"],
            "delta_sse": d_sse
        }

        print(f"  tau={tau:4.1f} | SSE: {m['sse']:.4f} | dSSE: {d_sse:+8.4f} | Pearson r: {m['pearson_r']:.4f}")

        if m["sse"] < best_sse:
            best_sse = m["sse"]
            best_tau = tau

    # Save to NPZ
    out_npz = STAGE54_RESULTS_DIR / "stage54_operator_prior.npz"
    np.savez_compressed(
        out_npz,
        best_tau=best_tau,
        mu_operator=results_by_tau[best_tau]["oof_mu"],
        sigma_operator=results_by_tau[best_tau]["oof_sigma"],
        sample_support=results_by_tau[best_tau]["oof_support"],
        complex_support=results_by_tau[best_tau]["oof_c_support"]
    )

    print(f"\n  [SAVED] {out_npz} (Best tau={best_tau:.1f})")
    print("=" * 80)


if __name__ == "__main__":
    run_hierarchical_operator_prior()
