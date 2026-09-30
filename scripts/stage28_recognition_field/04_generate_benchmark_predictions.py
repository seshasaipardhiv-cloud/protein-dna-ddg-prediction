"""
Stage 28 REF — Step 04: Generate Benchmark Predictions
=======================================================
Applies the frozen Stage 28 5-fold ensemble to the untouched benchmark set (N=976).

Pipeline:
    r_hat_bench = (1/5) Σ_k f_k(X_bench)         (mean fold ensemble)
    y_s28_raw  = calibrated(r_hat_bench)
    y_cand      = alpha * y_s28_raw + (1-alpha) * y_s26 + beta   (blended)

Also generates all 20 ablation/negative control predictions.

Saves:
    data/stage28_ref/final_predictions.npz

SIGN CONVENTION: ΔΔG_project = ΔG_WT - ΔG_MUT
"""

import os
import sys
import json
import pickle
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage28 import (
    Stage28Model,
    Stage28FeatureBundle,
    predict_from_bundle,
    generate_control_predictions,
    evaluate_controls,
)


def generate_predictions():
    print("=" * 80)
    print("STAGE 28 REF - STEP 04: GENERATE BENCHMARK PREDICTIONS")
    print("=" * 80)

    # ── Load benchmark features ───────────────────────────────────────────────
    data_bn = np.load("data/stage28_ref/features_bench.npz")
    y_true = data_bn['y'].astype(np.float64)
    bundle_bench_raw = Stage28FeatureBundle(
        phys_wt=data_bn['phys_wt'],
        phys_mut=data_bn['phys_mut'],
        delta_features=data_bn['delta_features'],
        esm_features=data_bn['esm_features'],
        geo_features=data_bn['geo_features'],
        dna_base_wt=data_bn['dna_base_wt'],
        dna_base_mut=data_bn['dna_base_mut'],
        dna_shape_wt=data_bn['dna_shape_wt'],
        dna_shape_mut=data_bn['dna_shape_mut'],
        dna_ctx=data_bn['dna_ctx'],
        y=y_true,
    )

    # ── Load Stage 26 baseline ────────────────────────────────────────────────
    s26_pred = np.load("data/stage26/stage26_final_predictions.npz")
    y_s26 = s26_pred['y_cand_raw'].astype(np.float64)

    # ── Load calibration ──────────────────────────────────────────────────────
    with open("data/stage28_ref/calibration.json") as f:
        calib = json.load(f)
    alpha = float(calib['alpha'])
    beta_bias = float(calib['beta_bias'])
    print(f"\n  Calibration: alpha={alpha:.6f}, beta_bias={beta_bias:.6f}")

    # ── Ensemble over 5 folds ─────────────────────────────────────────────────
    print("\n  Running 5-fold ensemble on benchmark...")
    fold_preds = []
    fold_delta_base = []
    fold_delta_shape = []
    fold_delta_ctx = []
    fold_uncertainty = []

    for fold_k in range(5):
        ckpt_path = f"models/stage28_ref/fold{fold_k}_model.pt"
        scaler_path = f"models/stage28_ref/fold{fold_k}_scaler.pkl"

        if not os.path.exists(ckpt_path):
            print(f"  ⚠ Fold {fold_k} checkpoint not found, skipping: {ckpt_path}")
            continue

        # Load scaler and apply
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)

        # Make a copy of the bundle to avoid corrupting it
        import copy
        bundle_scaled = copy.deepcopy(bundle_bench_raw)
        bundle_scaled = scaler.transform(bundle_scaled)

        # Load model
        model = Stage28Model(prot_latent=32, dna_shape_latent=8, dna_ctx_latent=16, rank=16)
        model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))

        # Predict
        out = predict_from_bundle(model, bundle_scaled)
        fold_preds.append(out['ddg_hat'])
        fold_delta_base.append(out['delta_base'])
        fold_delta_shape.append(out['delta_shape'])
        fold_delta_ctx.append(out['delta_context'])
        fold_uncertainty.append(out['uncertainty'])
        print(f"  Fold {fold_k}: done")

    if len(fold_preds) == 0:
        print("  ERROR: No fold checkpoints found! Run Step 02 first.")
        return

    # ── Ensemble mean ─────────────────────────────────────────────────────────
    y_s28_raw = np.mean(fold_preds, axis=0).astype(np.float64)
    delta_base_mean = np.mean(fold_delta_base, axis=0).astype(np.float64)
    delta_shape_mean = np.mean(fold_delta_shape, axis=0).astype(np.float64)
    delta_ctx_mean = np.mean(fold_delta_ctx, axis=0).astype(np.float64)
    uncertainty_mean = np.mean(fold_uncertainty, axis=0).astype(np.float64)

    # ── Apply thermodynamic calibration ──────────────────────────────────────
    y_cand_raw = alpha * y_s28_raw + (1 - alpha) * y_s26 + beta_bias

    # ── Generate ablation control predictions ─────────────────────────────────
    component_preds = {
        'recognition_matrix_only': alpha * y_s28_raw + (1 - alpha) * y_s26,  # no bias
        'no_protein_branch': y_s26.copy(),  # fallback
        'no_dna_branch': y_s26.copy(),
        'no_base_readout': alpha * (y_s28_raw - delta_base_mean) + (1 - alpha) * y_s26 + beta_bias,
        'no_shape_readout': alpha * (y_s28_raw - delta_shape_mean) + (1 - alpha) * y_s26 + beta_bias,
        'no_context': alpha * (y_s28_raw - delta_ctx_mean) + (1 - alpha) * y_s26 + beta_bias,
        'no_field_diff': y_s26.copy(),
    }

    controls = generate_control_predictions(
        y_true, y_s26, y_cand_raw, component_preds, seed=42
    )

    # ── Save predictions ──────────────────────────────────────────────────────
    save_dict = {
        'y_true': y_true,
        'y_s26': y_s26,
        'y_s28_raw': y_s28_raw,
        'y_cand_raw': y_cand_raw,
        'delta_base_mean': delta_base_mean,
        'delta_shape_mean': delta_shape_mean,
        'delta_ctx_mean': delta_ctx_mean,
        'uncertainty_mean': uncertainty_mean,
        'alpha': np.array([alpha]),
        'beta_bias': np.array([beta_bias]),
        'n_folds_used': np.array([len(fold_preds)]),
    }
    save_dict.update(controls)

    np.savez_compressed("data/stage28_ref/final_predictions.npz", **save_dict)
    print(f"\n  Saved: data/stage28_ref/final_predictions.npz")
    print(f"  N={len(y_true)}, folds used={len(fold_preds)}")

    print("\nStep 04 complete.")
    print("=" * 80)


if __name__ == '__main__':
    generate_predictions()
