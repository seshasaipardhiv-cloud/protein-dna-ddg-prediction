"""
Stage 53 - Step 11: Cross-Fold Stability & Sign Invariance
Evaluates stability of the consensus correction across fold partitions:
  - S_fold = |mean(C_f)| / (SD(C_f) + 10^-6)
  - G_fold = 1.0 if sign is invariant across folds, else 0.0
Produces results/stage53/stage53_fold_stability.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import STAGE53_RESULTS_DIR
from src.models.stage53.manifold import compute_cross_complex_manifold


def run_fold_stability():
    print("=" * 80)
    print("STAGE 53 - STEP 11: CROSS-FOLD STABILITY & SIGN INVARIANCE")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dev_data = np.load(STAGE53_RESULTS_DIR / "stage53_development_data.npz", allow_pickle=True)
    mutation_ids = dev_data["mutation_ids"]
    complex_ids = dev_data["complex_ids"]
    e_s47 = dev_data["e_stage47"]
    folds = dev_data["folds"]

    sig_data = np.load(STAGE53_RESULTS_DIR / "stage53_mutation_signatures.npz", allow_pickle=True)
    X_chem = sig_data["X_chem_tr"]
    X_geom = sig_data["X_geom_tr"]
    X_mech = sig_data["X_mech_tr"]
    X_all = np.column_stack([X_chem, X_geom, X_mech])

    unique_folds = np.unique(folds)
    n_folds = len(unique_folds)
    N = len(e_s47)

    # For each fold f, compute cross-complex consensus corrections
    # We test stability by predicting with training subsets
    fold_corrections = np.zeros((N, n_folds))

    for f_idx, f in enumerate(unique_folds):
        f_mask = (folds == f)
        # Use fold f as the training pool to evaluate the other mutations
        res = compute_cross_complex_manifold(
            X_train=X_all[f_mask],
            cids_train=complex_ids[f_mask],
            X_val=X_all,
            cids_val=complex_ids,
            e_train=e_s47[f_mask],
            k=5,
            use_pca=False
        )
        fold_corrections[:, f_idx] = res["C_median"]

    mean_C_f = np.mean(fold_corrections, axis=1)
    std_C_f = np.std(fold_corrections, axis=1)
    S_fold = np.abs(mean_C_f) / (std_C_f + 1e-6)

    # Check sign invariance: do all folds agree on direction?
    signs_f = np.sign(fold_corrections)
    all_positive = np.all(signs_f >= 0, axis=1)
    all_negative = np.all(signs_f <= 0, axis=1)
    is_sign_invariant = (all_positive | all_negative)
    G_fold = np.where(is_sign_invariant, 1.0, 0.0)

    df_fold = pd.DataFrame({
        "mutation_id": mutation_ids,
        "complex_id": complex_ids,
        "mean_fold_correction": mean_C_f,
        "std_fold_correction": std_C_f,
        "S_fold_stability": S_fold,
        "is_sign_invariant": is_sign_invariant,
        "G_fold": G_fold,
        "fold": folds
    })

    out_csv = STAGE53_RESULTS_DIR / "stage53_fold_stability.csv"
    df_fold.to_csv(out_csv, index=False)

    pct_inv = np.mean(G_fold) * 100.0
    print(f"  [SAVED] {out_csv} ({len(df_fold)} rows)")
    print(f"  Sign-invariant mutations: {int(np.sum(G_fold))}/{N} ({pct_inv:.1f}%)")
    print(f"  Median S_fold stability:  {np.median(S_fold):.4f}")
    print("=" * 80)


if __name__ == "__main__":
    run_fold_stability()
