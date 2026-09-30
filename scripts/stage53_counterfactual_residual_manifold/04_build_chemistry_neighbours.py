"""
Stage 53 - Step 04: Build Chemistry Manifold Neighbours (Manifold A)
Nearest-neighbour search in chemical delta space (charge, volume, hydropathy, polarity, etc.).
Strictly enforces cross-complex restriction: neighbours come from PDB != target PDB.
Evaluates k in [3, 5, 8, 12, 20] via 5-fold PDB GroupKFold.
Produces results/stage53/stage53_chem_neighbours.npz.
"""

import sys
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import STAGE53_RESULTS_DIR, compute_metrics
from src.models.stage53.manifold import compute_cross_complex_manifold


K_GRID = [3, 5, 8, 12, 20]


def run_build_chemistry_neighbours():
    print("=" * 80)
    print("STAGE 53 - STEP 04: BUILD CHEMISTRY MANIFOLD NEIGHBOURS (MANIFOLD A)")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load dev data and chemistry features
    dev_data = np.load(STAGE53_RESULTS_DIR / "stage53_development_data.npz", allow_pickle=True)
    y_true = dev_data["y_true"]
    y_s47 = dev_data["y_stage47"]
    e_s47 = dev_data["e_stage47"]
    cids = dev_data["complex_ids"]
    folds = dev_data["folds"]

    sig_data = np.load(STAGE53_RESULTS_DIR / "stage53_mutation_signatures.npz", allow_pickle=True)
    X_chem = sig_data["X_chem_tr"]

    base_sse = float(np.sum(e_s47**2))
    unique_folds = np.unique(folds)

    results_by_k = {}
    best_k = None
    best_sse = float("inf")

    for k in K_GRID:
        oof_c_mean = np.zeros_like(y_true)
        oof_c_median = np.zeros_like(y_true)
        oof_sign_agree = np.zeros_like(y_true)
        oof_min_dist = np.zeros_like(y_true)
        oof_mean_dist = np.zeros_like(y_true)

        for f in unique_folds:
            val_idx = (folds == f)
            tr_idx = ~val_idx

            res = compute_cross_complex_manifold(
                X_train=X_chem[tr_idx],
                cids_train=cids[tr_idx],
                X_val=X_chem[val_idx],
                cids_val=cids[val_idx],
                e_train=e_s47[tr_idx],
                k=k,
                use_pca=False
            )

            oof_c_mean[val_idx] = res["C_mean"]
            oof_c_median[val_idx] = res["C_median"]
            oof_sign_agree[val_idx] = res["sign_agreement"]
            oof_min_dist[val_idx] = res["min_distance"]
            oof_mean_dist[val_idx] = res["mean_distance"]

        # Evaluate raw unscaled addition
        m_mean = compute_metrics(y_true, y_s47 + oof_c_mean)
        m_med = compute_metrics(y_true, y_s47 + oof_c_median)

        d_sse_mean = m_mean["sse"] - base_sse
        d_sse_med = m_med["sse"] - base_sse

        results_by_k[k] = {
            "k": k,
            "C_mean": oof_c_mean,
            "C_median": oof_c_median,
            "sign_agreement": oof_sign_agree,
            "min_distance": oof_min_dist,
            "mean_distance": oof_mean_dist,
            "sse_mean": m_mean["sse"],
            "delta_sse_mean": d_sse_mean,
            "sse_median": m_med["sse"],
            "delta_sse_median": d_sse_med
        }

        min_sse_k = min(m_mean["sse"], m_med["sse"])
        if min_sse_k < best_sse:
            best_sse = min_sse_k
            best_k = k

        print(f"  k={k:2d} | Mean dSSE: {d_sse_mean:+7.2f} (r={m_mean['pearson_r']:.4f}) | Median dSSE: {d_sse_med:+7.2f} (r={m_med['pearson_r']:.4f})")

    # Save to NPZ
    out_file = STAGE53_RESULTS_DIR / "stage53_chem_neighbours.npz"
    np.savez_compressed(
        out_file,
        best_k=best_k,
        k_grid=np.array(K_GRID),
        C_mean=results_by_k[best_k]["C_mean"],
        C_median=results_by_k[best_k]["C_median"],
        sign_agreement=results_by_k[best_k]["sign_agreement"],
        min_distance=results_by_k[best_k]["min_distance"],
        mean_distance=results_by_k[best_k]["mean_distance"],
    )

    print(f"\n  [SAVED] {out_file} (Best k={best_k})")
    print("=" * 80)


if __name__ == "__main__":
    run_build_chemistry_neighbours()
