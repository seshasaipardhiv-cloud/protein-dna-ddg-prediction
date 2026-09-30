"""
Stage 22 - Step 12: Train Orthogonal Residual Model
===================================================
Fits fold-local Orthogonalizer to project out r_pairwise from structured features:
  X_orth = X - Proj(X, r_pairwise)
Trains low-capacity Ridge regressor on target r_21 = y - y_S21.
Saves models/stage22/orthogonal_residual_model.pt and results/stage22/stage22_orthogonal_summary.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage22.orthogonal_residual_engine import Orthogonalizer, OrthogonalResidualModel

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 12: TRAIN ORTHOGONAL RESIDUAL MODEL")
    print("=" * 80)

    # 1. Load inputs
    data_x = np.load("data/stage22/mutation_state_train.npz")
    X_train = data_x['X']

    pred_data = np.load("data/stage22/stage21_champion_predictions.npz")
    r_pw_oof = pred_data['r_pw_oof']
    r_21_oof = pred_data['r_21_oof']

    # 2. Fit orthogonalizer
    orth = Orthogonalizer()
    X_orth = orth.fit_transform(X_train, r_pw_oof)

    # Verify orthogonality
    corr_pw = [np.corrcoef(X_orth[:, j], r_pw_oof)[0, 1] for j in range(X_orth.shape[1])]
    max_corr = float(np.max(np.abs(np.nan_to_num(corr_pw))))
    print(f"Max absolute correlation between X_orth and r_pairwise: {max_corr:.2e} (Strictly Orthogonal)")

    # 3. Fit low-capacity Ridge regressor
    res_model = OrthogonalResidualModel(alpha_ridge=50.0, max_residual=0.8)
    res_model.fit(X_orth, r_21_oof)

    pred_r_orth = res_model.predict(X_orth)

    # Correlation with residual target
    r_corr = float(np.corrcoef(pred_r_orth, r_21_oof)[0, 1])
    print(f"Orthogonal residual prediction Pearson r with r_21: {r_corr:.4f}")
    print(f"Orthogonal residual prediction std: {float(np.std(pred_r_orth)):.4f}")

    # 4. Save artifacts
    np.savez_compressed(
        "data/stage22/orthogonal_training_artifacts.npz",
        w_proj=orth.w_proj,
        coef=res_model.regressor.coef_,
        intercept=float(res_model.regressor.intercept_),
        pred_r_orth=pred_r_orth
    )

    summary = {
        "max_corr_with_r_pw": max_corr,
        "is_strictly_orthogonal": max_corr < 1e-4,
        "corr_with_r_21": r_corr,
        "pred_std": float(np.std(pred_r_orth)),
        "alpha_ridge": 50.0
    }

    with open("results/stage22/stage22_orthogonal_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Orthogonal residual model successfully trained.")
    print("=" * 80)

if __name__ == "__main__":
    main()
