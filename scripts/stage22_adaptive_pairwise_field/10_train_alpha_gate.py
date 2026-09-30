"""
Stage 22 - Step 10: Train Contextual Alpha Gate
===============================================
Trains ContextualAlphaGate on training OOF data:
  alpha_i = 0.15 + 0.15 * tanh(W @ c_i + b)
Uses shrinkage regularization lambda * sum_i (alpha_i - 0.15)^2.
Saves models/stage22/contextual_alpha_gate.pt and results/stage22/stage22_alpha_gate_summary.json.
"""

import os
import sys
import json
import torch
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage22.adaptive_alpha_engine import ContextualAlphaGate

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 10: TRAIN CONTEXTUAL ALPHA GATE")
    print("=" * 80)

    # 1. Load data
    data_c = np.load("data/stage22/oof_adaptive_alpha_dataset.npz")
    C_train = data_c['C_train']
    feature_names = list(data_c['feature_names'])

    pred_data = np.load("data/stage22/stage21_champion_predictions.npz")
    y_train = pred_data['y_train']
    y_champ_oof = pred_data['y_champ_oof']
    r_pw_oof = pred_data['r_pw_oof']

    r_champ_oof = y_train - y_champ_oof

    # 2. Train gate
    gate = ContextualAlphaGate(in_dim=C_train.shape[1], lambda_shrink=0.05, lr=0.02, epochs=120)
    gate.fit(C_train, r_pw_oof, r_champ_oof)

    # 3. Predict alpha on train OOF
    alpha_oof = gate.predict_alpha(C_train)

    print(f"Learned Alpha OOF Distribution (N={len(alpha_oof)}):")
    print(f"  Mean   : {float(np.mean(alpha_oof)):.4f} (centered near 0.15)")
    print(f"  Median : {float(np.median(alpha_oof)):.4f}")
    print(f"  Std    : {float(np.std(alpha_oof)):.4f}")
    print(f"  Min    : {float(np.min(alpha_oof)):.4f}, Max : {float(np.max(alpha_oof)):.4f}")
    print(f"  Fraction alpha < 0.10      : {float(np.mean(alpha_oof < 0.10))*100:.2f}%")
    print(f"  Fraction 0.10 <= alpha <= 0.20 : {float(np.mean((alpha_oof >= 0.10) & (alpha_oof <= 0.20)))*100:.2f}%")
    print(f"  Fraction alpha > 0.20      : {float(np.mean(alpha_oof > 0.20))*100:.2f}%")

    # Evaluate OOF performance with learned alpha
    y_pred_adapt = y_champ_oof + alpha_oof * r_pw_oof
    sse_adapt = float(np.sum((y_train - y_pred_adapt) ** 2))
    sse_s21 = float(np.sum((y_train - pred_data['y_s21_oof']) ** 2))

    print(f"\nTraining OOF Comparison:")
    print(f"  Stage 21 OOF SSE (fixed alpha=0.15) : {sse_s21:.4f}")
    print(f"  Adaptive Alpha OOF SSE              : {sse_adapt:.4f}")
    print(f"  OOF ΔSSE (Adaptive vs Stage 21)     : {sse_adapt - sse_s21:+.4f}")

    # 4. Save model and summary
    os.makedirs("models/stage22", exist_ok=True)
    torch.save(gate.linear.state_dict(), "models/stage22/contextual_alpha_gate.pt")

    summary = {
        "n_train": len(alpha_oof),
        "mean_alpha": float(np.mean(alpha_oof)),
        "median_alpha": float(np.median(alpha_oof)),
        "std_alpha": float(np.std(alpha_oof)),
        "min_alpha": float(np.min(alpha_oof)),
        "max_alpha": float(np.max(alpha_oof)),
        "sse_s21_oof": sse_s21,
        "sse_adapt_oof": sse_adapt,
        "delta_sse_oof": sse_adapt - sse_s21
    }

    with open("results/stage22/stage22_alpha_gate_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Contextual alpha gate successfully trained and saved.")
    print("=" * 80)

if __name__ == "__main__":
    main()
