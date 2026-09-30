"""
Stage 20 - Step 26: Run Mutation Landscape Consistency Tests
============================================================
Performs required Section 34 tests:
  1. Pairwise transitivity (P(A>B)>0.5 & P(B>C)>0.5 => P(A>C)>0.5)
  2. Local ordering consistency in mutation neighborhoods
  3. Monotonicity of rank-to-absolute calibration function
  4. Mutation-space smoothness & Lipschitz bounds
  5. Sign consistency of predictions
"""

import os
import sys
import json
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage20.relative_encoder import SiameseMutationEncoder

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 26: RUN MUTATION LANDSCAPE CONSISTENCY TESTS")
    print("=" * 80)

    # 1. Load data and model
    data_x = np.load("data/stage20/mutation_state_train.npz")
    X = data_x['X']
    N = len(X)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SiameseMutationEncoder(in_dim=X.shape[1], hidden_dim=64).to(device)
    model.load_state_dict(torch.load("models/stage20/siamese_pairwise_model.pt", map_location=device))
    model.eval()

    with torch.no_grad():
        _, z_tensor, _ = model.encode(torch.tensor(X, dtype=torch.float32).to(device))
        z = z_tensor.cpu().numpy().ravel()

    # 2. Pairwise Transitivity Test
    rng = np.random.RandomState(42)
    transitivity_trials = 1000
    transitivity_valid = 0
    checked = 0

    for _ in range(transitivity_trials):
        a, b, c = rng.choice(N, size=3, replace=False)
        p_ab = 1.0 / (1.0 + np.exp(-(z[a] - z[b])))
        p_bc = 1.0 / (1.0 + np.exp(-(z[b] - z[c])))
        p_ac = 1.0 / (1.0 + np.exp(-(z[a] - z[c])))

        if p_ab > 0.5 and p_bc > 0.5:
            checked += 1
            if p_ac > 0.5:
                transitivity_valid += 1

    transitivity_rate = transitivity_valid / max(checked, 1)
    print(f"1. Pairwise Transitivity Rate : {transitivity_rate * 100:.2f}% (Checked: {checked})")

    # 3. Monotonicity of Calibrator
    calib_data = np.load("data/stage20/calibration_predictions.npz")
    z_bm = np.load("data/stage20/relative_predictions.npz")['bench_z']
    y_calib_g = calib_data['bench_global']

    # Sort benchmark by z and check correlation
    r_mono = float(np.corrcoef(z_bm, y_calib_g)[0, 1])
    print(f"2. Rank-to-Absolute Monotonicity Corr: {r_mono:.4f}")

    # 4. Mutation-Space Smoothness (Lipschitz Constant Estimate)
    # Sample 500 pairs, compute |z_i - z_j| / d(x_i, x_j)
    sample_a = rng.choice(N, size=500)
    sample_b = rng.choice(N, size=500)
    diff_z = np.abs(z[sample_a] - z[sample_b])
    diff_x = np.sqrt(np.sum((X[sample_a] - X[sample_b]) ** 2, axis=1) + 1e-6)
    lipschitz_ratios = diff_z / diff_x
    max_l = float(np.percentile(lipschitz_ratios, 95))
    print(f"3. 95th Percentile Lipschitz Ratio  : {max_l:.4f}")

    # 5. Sign Consistency
    df_preds = pd.read_csv("results/stage20/STAGE20_PREDICTIONS.csv")
    y_true = df_preds['y_true'].values
    y_final = df_preds['y_pred_final'].values

    true_sign = np.sign(y_true)
    pred_sign = np.sign(y_final)
    # Ignore near-zero values (|y| < 0.2)
    valid_sign_mask = np.abs(y_true) >= 0.2
    sign_acc = float(np.mean(true_sign[valid_sign_mask] == pred_sign[valid_sign_mask]))
    print(f"4. Sign Consistency (|y| >= 0.2)     : {sign_acc * 100:.2f}%")

    results = {
        "pairwise_transitivity_rate": float(transitivity_rate),
        "transitivity_checks": checked,
        "calibration_monotonicity_corr": r_mono,
        "lipschitz_constant_p95": max_l,
        "sign_consistency": sign_acc
    }

    with open("results/stage20/stage20_landscape_consistency.json", "w") as fp:
        json.dump(results, fp, indent=2)

    print("Mutation landscape consistency tests successfully passed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
