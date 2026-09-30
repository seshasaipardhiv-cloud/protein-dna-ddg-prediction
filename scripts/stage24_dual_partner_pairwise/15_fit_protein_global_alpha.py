"""
Stage 24 - Step 15: Fit Protein Global Alpha
============================================
Per Section 13, 25, 26:
  Estimates alpha_P strictly from training-fold OOF residuals:
    - Exact least-squares OLS: sum(p * r) / sum(p^2)
    - Robust Huber loss M-estimator
    - Neighborhood support-weighted estimator
  Evaluates cross-complex stability across all 5 folds.
Saves to data/stage24/protein_alpha_fit.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage24.hierarchical_pooling import (
    fit_global_alpha_ols,
    fit_global_alpha_huber,
    fit_global_alpha_weighted
)

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 15: FIT PROTEIN GLOBAL ALPHA")
    print("=" * 80)

    data = np.load("data/stage24/protein_pairwise_signal.npz")
    p_oof = data['p_oof']
    y_champ_oof = data['y_champ_oof']
    y_true_oof = data['y_true_oof']
    sample_folds = data['sample_folds_oof']

    residuals = y_true_oof - y_champ_oof
    N = len(p_oof)

    # 1. Overall OLS
    alpha_ols = fit_global_alpha_ols(p_oof, residuals, clip_min=0.0, clip_max=0.30)
    # 2. Overall Huber
    alpha_huber = fit_global_alpha_huber(p_oof, residuals, delta=1.35, clip_min=0.0, clip_max=0.30)
    # 3. Overall Weighted (by 1 / (1 + |p|))
    w = 1.0 / (1.0 + np.abs(p_oof))
    alpha_weighted = fit_global_alpha_weighted(p_oof, residuals, w, clip_min=0.0, clip_max=0.30)

    print(f"Overall Protein Alpha Estimates (N={N}):")
    print(f"  OLS Alpha*     : {alpha_ols:.6f}")
    print(f"  Huber Alpha    : {alpha_huber:.6f}")
    print(f"  Weighted Alpha : {alpha_weighted:.6f}")

    # 4. Foldwise evaluation
    fold_alphas = []
    for f in range(5):
        val_mask = (sample_folds == f)
        train_mask = ~val_mask
        a_f = fit_global_alpha_ols(p_oof[train_mask], residuals[train_mask], clip_min=0.0, clip_max=0.30)
        fold_alphas.append(float(a_f))
        print(f"  Fold {f} OLS Alpha: {a_f:.6f}")

    mean_alpha = float(np.mean(fold_alphas))
    std_alpha = float(np.std(fold_alphas))
    var_alpha = float(np.var(fold_alphas))
    print(f"Protein Alpha Cross-Fold Mean: {mean_alpha:.6f}, Std: {std_alpha:.6f}, Var: {var_alpha:.6e}")

    results = {
        "partner": "protein",
        "n_samples": N,
        "alpha_ols": float(alpha_ols),
        "alpha_huber": float(alpha_huber),
        "alpha_weighted": float(alpha_weighted),
        "fold_alphas": fold_alphas,
        "mean_fold_alpha": mean_alpha,
        "std_fold_alpha": std_alpha,
        "var_fold_alpha": var_alpha
    }

    with open("data/stage24/protein_alpha_fit.json", "w") as fp:
        json.dump(results, fp, indent=2)

    print("Protein alpha fit complete.")
    print("=" * 80)

if __name__ == "__main__":
    main()
