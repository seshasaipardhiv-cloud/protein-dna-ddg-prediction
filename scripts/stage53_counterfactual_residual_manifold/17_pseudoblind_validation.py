"""
Stage 53 - Step 17: Pseudo-Blind Complete-Complex Holdout Validation
Performs >= 100 random complete-complex holdout experiments (15-25 complexes each).
For each holdout:
  - Hides all targets in the held-out complexes.
  - Predicts using the winning candidate pipeline trained strictly on remaining complexes.
  - Compares against frozen Stage 47 baseline.
  - Computes per-complex delta SSE = SSE_53 - SSE_47.
Produces results/stage53/stage53_pseudoblind_results.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import STAGE53_RESULTS_DIR, compute_metrics
from src.models.stage53.manifold import compute_cross_complex_manifold


N_PSEUDOBLIND_ITERATIONS = 100
RANDOM_SEED = 53017


def run_pseudoblind_validation():
    print("=" * 80)
    print("STAGE 53 - STEP 17: PSEUDO-BLIND COMPLETE-COMPLEX HOLDOUT VALIDATION")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_align = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_alignment_audit.csv")
    sig_data = np.load(STAGE53_RESULTS_DIR / "stage53_mutation_signatures.npz", allow_pickle=True)
    winner_data = np.load(STAGE53_RESULTS_DIR / "stage53_winner_dev_predictions.npz", allow_pickle=True)

    winner_name = str(winner_data["winner_name"])
    best_cmax = float(winner_data["best_cmax"])
    print(f"  Validating winning candidate: {winner_name}")
    print(f"  C_max: {best_cmax:.3f}")

    y_true = df_align["y_true"].values
    y_s47 = df_align["y_stage47"].values
    e_s47 = df_align["e_stage47"].values
    cids = df_align["complex_id"].values
    unique_complexes = np.unique(cids)
    n_complexes = len(unique_complexes)

    X_chem = sig_data["X_chem_tr"]
    X_geom = sig_data["X_geom_tr"]
    X_mech = sig_data["X_mech_tr"]
    X_all = np.column_stack([X_chem, X_geom, X_mech])

    np.random.seed(RANDOM_SEED)

    iteration_results = []
    per_complex_deltas = []

    print(f"  Running {N_PSEUDOBLIND_ITERATIONS} pseudo-blind complete-complex splits...")

    for it in range(N_PSEUDOBLIND_ITERATIONS):
        # Sample 15 to 25 complete complexes to hold out
        n_holdout = np.random.randint(15, 26)
        holdout_cids = np.random.choice(unique_complexes, size=n_holdout, replace=False)
        holdout_mask = np.isin(cids, holdout_cids)
        train_mask = ~holdout_mask

        # Predict held-out complexes using cross-complex manifold from train pool
        res_chem = compute_cross_complex_manifold(
            X_train=X_chem[train_mask], cids_train=cids[train_mask],
            X_val=X_chem[holdout_mask], cids_val=cids[holdout_mask],
            e_train=e_s47[train_mask], k=5, use_pca=False
        )
        res_geom = compute_cross_complex_manifold(
            X_train=X_geom[train_mask], cids_train=cids[train_mask],
            X_val=X_geom[holdout_mask], cids_val=cids[holdout_mask],
            e_train=e_s47[train_mask], k=5, use_pca=False
        )
        res_mech = compute_cross_complex_manifold(
            X_train=X_mech[train_mask], cids_train=cids[train_mask],
            X_val=X_mech[holdout_mask], cids_val=cids[holdout_mask],
            e_train=e_s47[train_mask], k=5, use_pca=False
        )
        res_pca = compute_cross_complex_manifold(
            X_train=X_all[train_mask], cids_train=cids[train_mask],
            X_val=X_all[holdout_mask], cids_val=cids[holdout_mask],
            e_train=e_s47[train_mask], k=5, use_pca=True, pca_components=6
        )

        C_mat = np.column_stack([
            res_chem["C_median"],
            res_geom["C_median"],
            res_mech["C_median"],
            res_pca["C_median"]
        ])
        C_cons = np.median(C_mat, axis=1)

        # Trust gates
        sign_cons = np.sign(C_cons)
        N_agree = np.sum(np.sign(C_mat) == sign_cons[:, None], axis=1)
        G_manifold = np.where(N_agree >= 3, 1.0, 0.0)

        A_mean = np.mean([
            res_chem["sign_agreement"],
            res_geom["sign_agreement"],
            res_mech["sign_agreement"],
            res_pca["sign_agreement"]
        ], axis=0)
        G_sign = np.clip(A_mean, 0.0, 1.0) ** 2.0

        min_dists = np.minimum.reduce([
            res_chem["min_distance"],
            res_geom["min_distance"],
            res_mech["min_distance"],
            res_pca["min_distance"]
        ])
        G_dist = np.exp(-min_dists / 5.0)

        # Composite gate
        G_gate = G_sign * G_manifold * G_dist

        # Apply clipping
        corr_val = G_gate * np.clip(C_cons, -best_cmax, best_cmax)

        y_true_val = y_true[holdout_mask]
        y_s47_val = y_s47[holdout_mask]
        y_s53_val = y_s47_val + corr_val
        val_cids = cids[holdout_mask]

        sse_47_split = float(np.sum((y_true_val - y_s47_val)**2))
        sse_53_split = float(np.sum((y_true_val - y_s53_val)**2))
        delta_sse_split = sse_53_split - sse_47_split

        iteration_results.append({
            "iteration": it,
            "n_complexes": n_holdout,
            "n_mutations": int(np.sum(holdout_mask)),
            "sse_47": sse_47_split,
            "sse_53": sse_53_split,
            "delta_sse": delta_sse_split,
            "median_abs_corr": float(np.median(np.abs(corr_val))),
            "max_abs_corr": float(np.max(np.abs(corr_val)))
        })

        # Per complex delta SSE
        for hc in holdout_cids:
            c_mask = (val_cids == hc)
            if np.sum(c_mask) > 0:
                c_sse_47 = float(np.sum((y_true_val[c_mask] - y_s47_val[c_mask])**2))
                c_sse_53 = float(np.sum((y_true_val[c_mask] - y_s53_val[c_mask])**2))
                per_complex_deltas.append(c_sse_53 - c_sse_47)

        if (it + 1) % 25 == 0:
            print(f"    Completed {it+1:3d}/{N_PSEUDOBLIND_ITERATIONS} splits...")

    df_iter = pd.DataFrame(iteration_results)
    out_csv = STAGE53_RESULTS_DIR / "stage53_pseudoblind_results.csv"
    df_iter.to_csv(out_csv, index=False)

    med_delta_sse = float(np.median(df_iter["delta_sse"]))
    mean_delta_sse = float(np.mean(df_iter["delta_sse"]))
    pct_improving_splits = float(np.mean(df_iter["delta_sse"] < 0.0) * 100.0)
    med_complex_delta = float(np.median(per_complex_deltas))

    print(f"\n  [SAVED] {out_csv} ({len(df_iter)} splits)")
    print(f"  Pseudo-blind Split Results:")
    print(f"    Median Delta SSE:            {med_delta_sse:+.4f}")
    print(f"    Mean Delta SSE:              {mean_delta_sse:+.4f}")
    print(f"    Splits with Delta SSE < 0:   {pct_improving_splits:.1f}%")
    print(f"    Median per-complex Delta SSE: {med_complex_delta:+.4f}")

    # Section 25 Test B Audit
    test_b_pass = (med_delta_sse < 0.0)
    print(f"\n  Section 25 Test B (Median Delta SSE < 0): {'PASS' if test_b_pass else 'FAIL'} (Median dSSE = {med_delta_sse:+.4f})")
    print("=" * 80)
    return test_b_pass


if __name__ == "__main__":
    run_pseudoblind_validation()
