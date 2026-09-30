"""
Stage 30 — Step 04: Fit Kernel Model & Calibrate Adaptive Shrinkage
===================================================================
1. Tunes Adaptive Shrinkage (alpha_max in [0.0, 0.02, 0.05, 0.10, 0.15, 0.20])
   strictly on Training OOF data (N=850).
2. Tunes Kernel Regression bandwidth (sigma in [1.0, 2.0, 2.5, 3.0, 4.0, 5.0])
   strictly on Training OOF data via 5-fold cross-validation.
3. Fits Transformation Metric Learning model (correlation-weighted dimensions)
   strictly on Training folds.
4. Identifies optimal hyperparameters based on OOF SSE / R² and saves them.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage30 import (
    AdaptiveShrinkage,
    TransformationKernelModel,
    TransformationMetricModel,
    MutationTransformation,
    compute_metrics,
)


def main():
    print("=" * 80)
    print("STAGE 30 — STEP 04: FIT KERNEL MODEL & CALIBRATE ADAPTIVE SHRINKAGE")
    print("=" * 80)

    os.makedirs("data/stage30", exist_ok=True)
    os.makedirs("results/stage30", exist_ok=True)

    # 1. Load OOF data
    oof_res_file = np.load("data/stage30/stage26_oof_residuals.npz")
    y_true = oof_res_file["y_true"]
    y_s26_oof = oof_res_file["y_s26_oof"]
    oof_residuals = oof_res_file["residuals"]
    folds = oof_res_file["folds"]

    ret_oof = np.load("data/stage30/oof_retrieval_results.npz")
    oof_r_hat = ret_oof["oof_r_hat"]
    oof_nearest_d = ret_oof["oof_nearest_d"]
    oof_variance = ret_oof["oof_variance"]
    oof_mean_transport = ret_oof["oof_mean_transport"]

    train_trans = np.load("data/stage30/transformations_train.npz")
    meta_train = pd.read_parquet("data/stage30/transformation_meta_train.parquet")

    # Baseline Stage 26 OOF performance
    base_metrics = compute_metrics(y_true, y_s26_oof)
    print(f"Baseline Stage 26 OOF: SSE={base_metrics['sse']:.4f}, R2={base_metrics['r2']:.4f}, MAE={base_metrics['mae']:.4f}")

    # 2. Grid Search for Adaptive Shrinkage alpha_max
    print("\nEvaluating Adaptive Shrinkage alpha_max grid on Training OOF...")
    alpha_candidates = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20]
    tau_novelty = float(np.percentile(oof_nearest_d, 66.67))  # Training-derived scale
    max_d_cutoff = float(np.percentile(oof_nearest_d, 95.0))   # Zero-shift above p95

    shrinkage_results = []
    best_alpha_max = 0.0
    best_sse = base_metrics['sse']

    for a_max in alpha_candidates:
        shrink = AdaptiveShrinkage(
            alpha_max=a_max,
            tau_novelty=tau_novelty,
            max_novelty_cutoff=max_d_cutoff,
            max_variance_cutoff=1.5,
        )

        corrections = np.zeros(len(y_true), dtype=np.float64)
        alphas = np.zeros(len(y_true), dtype=np.float64)
        for i in range(len(y_true)):
            corr_i, a_i = shrink.apply_shrinkage(
                transferred_residual=oof_r_hat[i],
                nearest_distance=oof_nearest_d[i],
                retrieval_variance=oof_variance[i],
                mean_transport_quality=oof_mean_transport[i],
            )
            corrections[i] = corr_i
            alphas[i] = a_i

        y_cand_oof = y_s26_oof + corrections
        m = compute_metrics(y_true, y_cand_oof)

        shrinkage_results.append({
            'alpha_max': a_max,
            'sse': m['sse'],
            'r2': m['r2'],
            'mae': m['mae'],
            'rmse': m['rmse'],
            'pearson_r': m['pearson_r'],
            'mean_alpha': float(np.mean(alphas)),
            'mean_correction': float(np.mean(np.abs(corrections))),
            'delta_sse': m['sse'] - base_metrics['sse'],
        })

        if m['sse'] < best_sse:
            best_sse = m['sse']
            best_alpha_max = a_max

    df_shrink = pd.DataFrame(shrinkage_results)
    df_shrink.to_csv("results/stage30/oof_shrinkage_calibration.csv", index=False)
    print(df_shrink.to_string(index=False))
    print(f"\nOptimal OOF alpha_max: {best_alpha_max} (SSE={best_sse:.4f}, baseline={base_metrics['sse']:.4f})")

    # 3. 5-Fold Cross-Validation for Kernel Model Bandwidth
    print("\nEvaluating Kernel Regression bandwidth sigma on 5-fold Training OOF...")
    train_trans_objs = []
    for i in range(len(meta_train)):
        r = meta_train.iloc[i]
        train_trans_objs.append(MutationTransformation(
            t_chem=train_trans['t_chem'][i],
            t_geom=train_trans['t_geom'][i],
            t_contact=train_trans['t_contact'][i],
            t_shape=train_trans['t_shape'][i],
            t_full=train_trans['t_full'][i],
            wt_entity=str(r['wt_entity']),
            mut_entity=str(r['mut_entity']),
            is_dna=bool(r['is_dna']),
            mutation_class=str(r.get('mutation_tag', 'UNKNOWN')),
        ))

    sigmas = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    unique_folds = sorted(np.unique(folds))
    kernel_results = []
    best_sigma = 2.5
    best_kernel_sse = base_metrics['sse']

    for sig in sigmas:
        oof_kernel_preds = np.zeros(len(y_true), dtype=np.float64)
        for f in unique_folds:
            val_idx = np.where(folds == f)[0]
            trn_idx = np.where(folds != f)[0]

            trn_trans_f = [train_trans_objs[j] for j in trn_idx]
            trn_res_f = oof_residuals[trn_idx]
            val_trans_f = [train_trans_objs[j] for j in val_idx]

            k_model = TransformationKernelModel(sigma=sig, ridge=1e-3)
            k_model.fit(trn_trans_f, trn_res_f)
            pred_res_val = k_model.predict(val_trans_f)
            oof_kernel_preds[val_idx] = pred_res_val

        # Add small shrinkage for kernel residual addition
        y_kernel_oof = y_s26_oof + 0.05 * oof_kernel_preds
        km = compute_metrics(y_true, y_kernel_oof)
        kernel_results.append({
            'sigma': sig,
            'sse': km['sse'],
            'r2': km['r2'],
            'mae': km['mae'],
            'rmse': km['rmse'],
            'pearson_r': km['pearson_r'],
            'delta_sse': km['sse'] - base_metrics['sse'],
        })
        if km['sse'] < best_kernel_sse:
            best_kernel_sse = km['sse']
            best_sigma = sig

    df_kernel = pd.DataFrame(kernel_results)
    print(df_kernel.to_string(index=False))
    print(f"Optimal Kernel sigma: {best_sigma}")

    # 4. Fit Metric Learning Model on Training Data
    print("\nFitting Transformation Metric Model (correlation-weighted dimensions)...")
    metric_model = TransformationMetricModel(dim=52)
    metric_model.fit(train_trans_objs, oof_residuals)
    print(f"  ✓ Fitted weights: min={np.min(metric_model.weights):.4f}, max={np.max(metric_model.weights):.4f}, mean={np.mean(metric_model.weights):.4f}")

    # 5. Save Calibrated Hyperparameters
    calibrated = {
        "alpha_max": float(best_alpha_max),
        "tau_novelty": float(tau_novelty),
        "max_novelty_cutoff": float(max_d_cutoff),
        "max_variance_cutoff": 1.5,
        "kernel_sigma": float(best_sigma),
        "metric_weights": metric_model.weights.tolist(),
        "baseline_oof_sse": float(base_metrics['sse']),
        "best_shrinkage_oof_sse": float(best_sse),
    }

    with open("data/stage30/calibrated_hyperparameters.json", "w") as fp:
        json.dump(calibrated, fp, indent=2)

    print("  ✓ Saved data/stage30/calibrated_hyperparameters.json")
    print("\nStep 04 completed successfully.\n")


if __name__ == "__main__":
    main()
