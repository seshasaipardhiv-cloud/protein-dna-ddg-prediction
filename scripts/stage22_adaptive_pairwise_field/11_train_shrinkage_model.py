"""
Stage 22 - Step 11: Train Two-Stage Shrinkage Model
===================================================
Trains TwoStageShrinkageModel on training OOF data:
  alpha_i = 0.15 * clip(1.0 + tanh(W @ c_i), 0.0, 2.0)
Saves models/stage22/two_stage_shrinkage_model.pt and results/stage22/stage22_shrinkage_summary.json.
"""

import os
import sys
import json
import torch
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage22.adaptive_alpha_engine import TwoStageShrinkageModel

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 11: TRAIN TWO-STAGE SHRINKAGE MODEL")
    print("=" * 80)

    # 1. Load data
    data_c = np.load("data/stage22/oof_adaptive_alpha_dataset.npz")
    C_train = data_c['C_train']

    pred_data = np.load("data/stage22/stage21_champion_predictions.npz")
    y_train = pred_data['y_train']
    y_champ_oof = pred_data['y_champ_oof']
    r_pw_oof = pred_data['r_pw_oof']
    r_champ_oof = y_train - y_champ_oof

    # 2. Train model
    model = TwoStageShrinkageModel(in_dim=C_train.shape[1], alpha_0=0.15)
    model.fit(C_train, r_pw_oof, r_champ_oof, epochs=120)

    # 3. Predict alpha
    alpha_two_stage = model.predict_alpha(C_train)

    print(f"Two-Stage Alpha Distribution (N={len(alpha_two_stage)}):")
    print(f"  Mean   : {float(np.mean(alpha_two_stage)):.4f}")
    print(f"  Median : {float(np.median(alpha_two_stage)):.4f}")
    print(f"  Std    : {float(np.std(alpha_two_stage)):.4f}")
    print(f"  Min    : {float(np.min(alpha_two_stage)):.4f}, Max : {float(np.max(alpha_two_stage)):.4f}")

    torch.save(model.linear.state_dict(), "models/stage22/two_stage_shrinkage_model.pt")

    summary = {
        "mean_alpha": float(np.mean(alpha_two_stage)),
        "std_alpha": float(np.std(alpha_two_stage)),
        "min_alpha": float(np.min(alpha_two_stage)),
        "max_alpha": float(np.max(alpha_two_stage))
    }
    with open("results/stage22/stage22_shrinkage_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Two-stage shrinkage model successfully trained.")
    print("=" * 80)

if __name__ == "__main__":
    main()
