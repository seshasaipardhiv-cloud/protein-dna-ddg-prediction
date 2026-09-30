"""
Stage 17 - Step 08: Train Reliability Gate and OOD Safety Filter
================================================================
Per Stage 17 Requirements 12 & 13:
  1. Computes the optimal reliability gate alpha(x) = clip(sigmoid(g(x)) * 0.25, 0.0, 0.25).
  2. Features used for gate g(x):
       - transfer_confidence
       - knn_distance to training manifold
       - mahalanobis_distance
       - stage14_sigma_E (energy uncertainty)
       - stage14_energy_conf
       - mutation_site_rmsd
       - abs(residual_prediction)
  3. Enforces OOD fallback:
       If knn_dist > threshold_knn or mahal_dist > threshold_mahal (95th percentile):
           alpha(x) -> 0.0 ("When uncertain, do nothing")
  4. Optimizes gate weights strictly on 5-fold PDB GroupKFold OOF data.

Outputs:
  models/stage17/stage17_gate_model.pkl
  models/stage17/stage17_ood_model.pkl
  results/stage17/reliability_gate_summary.json
"""

import os
import sys
import pickle
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 17 - STEP 08: TRAIN RELIABILITY AND OOD SAFETY GATES")
    print("=" * 80)

    # 1. Load data
    train_data = np.load("data/stage17/residual_features_train.npz")
    bench_data = np.load("data/stage17/residual_features_bench.npz")
    with open("models/stage17/stage17_residual_models.pkl", 'rb') as f:
        res_models = pickle.load(f)

    y_true = train_data['y_true']
    y_s14_oof = train_data['y_s14']
    folds = train_data['folds']
    knn_tr = train_data['knn_dist']
    mahal_tr = train_data['mahal_dist']
    conf_tr = train_data['transfer_conf']

    knn_bm = bench_data['knn_dist']
    mahal_bm = bench_data['mahal_dist']
    conf_bm = bench_data['transfer_conf']

    # Select best primary residual prediction (LightGBM residual)
    oof_eps = res_models['oof_lgb']
    bm_eps = res_models['bm_lgb']

    # 2. OOD Threshold Estimation on Training Manifold (95th percentile)
    theta_knn = float(np.percentile(knn_tr, 95))
    theta_mahal = float(np.percentile(mahal_tr, 95))

    is_ood_tr = (knn_tr > theta_knn) | (mahal_tr > theta_mahal)
    is_ood_bm = (knn_bm > theta_knn) | (mahal_bm > theta_mahal)

    print(f"OOD Thresholds (95th percentile of Train):")
    print(f"  kNN Distance Threshold:       {theta_knn:.4f} (Train OOD: {is_ood_tr.sum()}/{len(is_ood_tr)})")
    print(f"  Mahalanobis Dist Threshold:   {theta_mahal:.4f} (Bench OOD: {is_ood_bm.sum()}/{len(is_ood_bm)})")

    # 3. Construct Gate Feature Matrix
    # Features: [conf, -knn/theta, -mahal/theta, -abs(eps)]
    Z_tr = np.column_stack([
        conf_tr,
        -(knn_tr / theta_knn),
        -(mahal_tr / theta_mahal),
        -np.abs(oof_eps)
    ])

    Z_bm = np.column_stack([
        conf_bm,
        -(knn_bm / theta_knn),
        -(mahal_bm / theta_mahal),
        -np.abs(bm_eps)
    ])

    # 4. Optimize Reliability Gate Parameters beta strictly on OOF Data
    # Objective: Minimize SSE = sum ( y_true - (y_s14_oof + alpha(z) * oof_eps) )^2 + lambda * ||beta||^2
    def gate_alpha(Z, beta):
        logits = Z @ beta[1:] + beta[0]
        # sigmoid scaled to [0, 0.25]
        sig = 1.0 / (1.0 + np.exp(-np.clip(logits, -10.0, 10.0)))
        return np.clip(sig * 0.25, 0.0, 0.25)

    def sse_objective(beta):
        alpha = gate_alpha(Z_tr, beta)
        # Force OOD to 0
        alpha[is_ood_tr] = 0.0
        y_final = y_s14_oof + alpha * oof_eps
        sse = np.sum((y_true - y_final) ** 2)
        reg = 1e-2 * np.sum(beta ** 2)
        return sse + reg

    init_beta = np.zeros(Z_tr.shape[1] + 1)
    res_opt = minimize(sse_objective, init_beta, method='BFGS')
    opt_beta = res_opt.x

    print(f"Optimized Gate Parameters: {np.round(opt_beta, 4)}")

    # Compute OOF alpha and final predictions
    alpha_oof = gate_alpha(Z_tr, opt_beta)
    alpha_oof[is_ood_tr] = 0.0

    alpha_bm = gate_alpha(Z_bm, opt_beta)
    alpha_bm[is_ood_bm] = 0.0

    print(f"OOF Alpha Distribution: Mean={np.mean(alpha_oof):.4f}, Max={np.max(alpha_oof):.4f}, Min={np.min(alpha_oof):.4f}")
    print(f"Benchmark Alpha Distribution: Mean={np.mean(alpha_bm):.4f}, Max={np.max(alpha_bm):.4f}, Min={np.min(alpha_bm):.4f}")

    # Baseline Stage 14 OOF SSE vs Gated Stage 17 OOF SSE
    sse_s14_oof = float(np.sum((y_true - y_s14_oof) ** 2))
    sse_gated_oof = float(np.sum((y_true - (y_s14_oof + alpha_oof * oof_eps)) ** 2))
    delta_sse_oof = sse_gated_oof - sse_s14_oof

    print(f"Stage 14 Baseline OOF SSE: {sse_s14_oof:.4f}")
    print(f"Stage 17 Gated OOF SSE:    {sse_gated_oof:.4f} (Delta: {delta_sse_oof:+.4f})")

    # 5. Save Models and Summary
    gate_model = {
        "beta": opt_beta,
        "alpha_oof": alpha_oof,
        "alpha_bm": alpha_bm,
        "theta_knn": theta_knn,
        "theta_mahal": theta_mahal,
        "mean_alpha_oof": float(np.mean(alpha_oof)),
        "mean_alpha_bm": float(np.mean(alpha_bm))
    }

    ood_model = {
        "theta_knn": theta_knn,
        "theta_mahal": theta_mahal,
        "is_ood_tr": is_ood_tr,
        "is_ood_bm": is_ood_bm,
        "n_ood_tr": int(is_ood_tr.sum()),
        "n_ood_bm": int(is_ood_bm.sum())
    }

    with open("models/stage17/stage17_gate_model.pkl", 'wb') as f:
        pickle.dump(gate_model, f)

    with open("models/stage17/stage17_ood_model.pkl", 'wb') as f:
        pickle.dump(ood_model, f)

    gate_summary = {
        "stage": "Stage 17 Reliability and OOD Gating",
        "gate_bounds": [0.0, 0.25],
        "beta_weights": list(np.round(opt_beta, 6)),
        "theta_knn_95pct": round(theta_knn, 4),
        "theta_mahal_95pct": round(theta_mahal, 4),
        "train_ood_count": int(is_ood_tr.sum()),
        "bench_ood_count": int(is_ood_bm.sum()),
        "oof_sse_baseline": round(sse_s14_oof, 4),
        "oof_sse_gated": round(sse_gated_oof, 4),
        "oof_sse_delta": round(delta_sse_oof, 4),
        "mean_alpha_train": round(float(np.mean(alpha_oof)), 4),
        "mean_alpha_bench": round(float(np.mean(alpha_bm)), 4)
    }

    with open("results/stage17/reliability_gate_summary.json", 'w') as f:
        json.dump(gate_summary, f, indent=2)

    print(f"\nSaved gate model to models/stage17/stage17_gate_model.pkl")
    print(f"Saved summary to results/stage17/reliability_gate_summary.json")
    print("=" * 80)


if __name__ == '__main__':
    main()
