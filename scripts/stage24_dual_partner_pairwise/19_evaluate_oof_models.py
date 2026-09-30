"""
Stage 24 - Step 19: Evaluate OOF Models
=======================================
Evaluates OOF performance across all candidate configurations (Models A–Q)
to determine the best pre-benchmark configuration strictly from training OOF data.
Saves to results/stage24/stage24_oof_evaluation.json.
"""

import os
import sys
import json
import numpy as np

def compute_metrics(y_true, y_pred):
    sse = float(np.sum((y_true - y_pred) ** 2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (sse / sst) if sst > 1e-6 else 0.0
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-6 else 0.0
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {"r2": r2, "sse": sse, "r": r, "mae": mae, "rmse": rmse}

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 19: EVALUATE OOF MODELS")
    print("=" * 80)

    data = np.load("data/stage24/grouped_oof_predictions.npz")
    y_true = data['y_true']
    y_champ = data['y_champ']
    m_base = compute_metrics(y_true, y_champ)

    print(f"Base Champion OOF: SSE = {m_base['sse']:.4f}, R² = {m_base['r2']:.6f}, r = {m_base['r']:.4f}")

    results = {}
    models = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q']

    for m in models:
        key = f"y_{m}"
        if key in data:
            yp = data[key]
            metrics = compute_metrics(y_true, yp)
            metrics['delta_sse_vs_base'] = float(metrics['sse'] - m_base['sse'])
            metrics['delta_r2_vs_base'] = float(metrics['r2'] - m_base['r2'])
            results[m] = metrics
            print(f"  Model {m:1s}: SSE={metrics['sse']:.4f} (Δ={metrics['delta_sse_vs_base']:+.4f}), R²={metrics['r2']:.6f}, r={metrics['r']:.4f}")

    # Determine best OOF model among A-F
    primary_models = ['B', 'C', 'D', 'E', 'F']
    best_primary = min(primary_models, key=lambda m: results[m]['sse'])
    print(f"\nBest Primary Candidate on OOF: Model {best_primary} (SSE={results[best_primary]['sse']:.4f})")

    out_data = {
        "base_champion_oof": m_base,
        "models": results,
        "best_primary_model": best_primary
    }

    with open("results/stage24/stage24_oof_evaluation.json", "w") as fp:
        json.dump(out_data, fp, indent=2)

    print("OOF evaluation complete.")
    print("=" * 80)

if __name__ == "__main__":
    main()
