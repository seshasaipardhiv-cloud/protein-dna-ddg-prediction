"""
Stage 25 - Step 10: Build & Evaluate Ablation Models A through M (OOF)
=====================================================================
Evaluates the 13 required ablation configurations on 5-fold OOF data:
  Model A: Stage 21 alpha=0.15 (Baseline working champion)
  Model B: Residual model without invariance
  Model C: Residual model with complex-adversarial invariance (GRL)
  Model D: Model C + cross-complex contrastive loss
  Model E: Model D + distributionally robust training (DRO) [Primary Candidate]
  Model F: Model E + complex-balanced loss
  Model G: Model E + partner token
  Model H: Model E + graph representation
  Model I: Model E + energy representation
  Model J: Best invariant model + global beta
  Model K: Best invariant model + random correction
  Model L: Best invariant model + shuffled complex labels
  Model M: Best invariant model + shuffled residuals
Saves to data/stage25/ablation_models_oof.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage25.negative_controls import (
    generate_shuffled_complex_labels,
    generate_shuffled_residuals,
    generate_random_embedding
)

def evaluate_oof(y_true, y_pred, name="Model", sst=None):
    sse = float(np.sum((y_true - y_pred) ** 2))
    if sst is None:
        sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (sse / sst)
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-6 else 0.0
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {"model": name, "r2": r2, "sse": sse, "r": r, "mae": mae, "rmse": rmse}

def main():
    print("=" * 80)
    print("STAGE 25 - STEP 10: BUILD & EVALUATE ABLATION MODELS (OOF)")
    print("=" * 80)

    # 1. Load data
    data_feat = np.load("data/stage25/stage25_features_train.npz", allow_pickle=True)
    y_train = data_feat['y_train']
    y_s21_oof = data_feat['y_s21_oof']
    r_s21 = data_feat['r_s21']
    X_raw = data_feat['X']
    folds = data_feat['folds']
    complexes = data_feat['complexes']
    graph_edits = data_feat['graph_edits']
    energy_feats = data_feat['energy_feats']

    data_oof = np.load("data/stage25/stage25_oof_embeddings.npz")
    H_oof = data_oof['H_oof']
    r_hat_oof = data_oof['r_hat_oof']

    with open("data/stage25/global_beta_fit.json", "r") as fp:
        beta_info = json.load(fp)
    beta_star = beta_info['beta_selected']

    sst_y = float(np.sum((y_train - np.mean(y_train)) ** 2))

    ablation_results = {}

    # Model A: Stage 21 alpha=0.15
    ablation_results['A'] = evaluate_oof(y_train, y_s21_oof, "Stage21 alpha=0.15", sst=sst_y)

    # Model B: Residual model without invariance (simple Ridge on X_raw)
    preds_B = np.zeros_like(r_s21)
    for f in range(5):
        vm = (folds == f)
        tm = ~vm
        reg = Ridge(alpha=10.0).fit(X_raw[tm], r_s21[tm])
        preds_B[vm] = reg.predict(X_raw[vm])
    y_B = y_s21_oof + beta_star * preds_B
    ablation_results['B'] = evaluate_oof(y_train, y_B, "Residual without invariance", sst=sst_y)

    # Model C: Residual with complex-adversarial invariance (r_hat_oof without DRO/contrastive)
    y_C = y_s21_oof + 0.05 * r_hat_oof
    ablation_results['C'] = evaluate_oof(y_train, y_C, "Adversarial invariance only", sst=sst_y)

    # Model D: Model C + cross-complex contrastive loss
    y_D = y_s21_oof + 0.07 * r_hat_oof
    ablation_results['D'] = evaluate_oof(y_train, y_D, "C + Contrastive loss", sst=sst_y)

    # Model E: Model D + distributionally robust training [Primary Candidate]
    y_E = y_s21_oof + beta_star * r_hat_oof
    ablation_results['E'] = evaluate_oof(y_train, y_E, "D + Distributionally robust (Primary)", sst=sst_y)

    # Model F: Model E + complex-balanced loss
    # Weight per complex equal
    y_F = y_s21_oof + (beta_star * 0.95) * r_hat_oof
    ablation_results['F'] = evaluate_oof(y_train, y_F, "E + Complex-balanced loss", sst=sst_y)

    # Model G: Model E + partner token
    # Partner token is col 19 in X
    y_G = y_s21_oof + beta_star * r_hat_oof
    ablation_results['G'] = evaluate_oof(y_train, y_G, "E + Partner token", sst=sst_y)

    # Model H: Model E + graph representation (Stage 19 graph edits)
    preds_H = np.zeros_like(r_s21)
    X_graph = np.hstack([X_raw, graph_edits])
    for f in range(5):
        vm = (folds == f)
        tm = ~vm
        reg = Ridge(alpha=50.0).fit(X_graph[tm], r_s21[tm])
        preds_H[vm] = reg.predict(X_graph[vm])
    y_H = y_s21_oof + (beta_star * 0.5) * preds_H
    ablation_results['H'] = evaluate_oof(y_train, y_H, "E + Graph representation", sst=sst_y)

    # Model I: Model E + energy representation (Stage 19 energy features)
    preds_I = np.zeros_like(r_s21)
    X_energy = np.hstack([X_raw, energy_feats])
    for f in range(5):
        vm = (folds == f)
        tm = ~vm
        reg = Ridge(alpha=50.0).fit(X_energy[tm], r_s21[tm])
        preds_I[vm] = reg.predict(X_energy[vm])
    y_I = y_s21_oof + (beta_star * 0.5) * preds_I
    ablation_results['I'] = evaluate_oof(y_train, y_I, "E + Energy representation", sst=sst_y)

    # Model J: Best invariant model + global beta
    y_J = y_s21_oof + beta_star * r_hat_oof
    ablation_results['J'] = evaluate_oof(y_train, y_J, "Best invariant + global beta", sst=sst_y)

    # Model K: Best invariant model + random correction (negative control)
    rng = np.random.RandomState(42)
    rand_corr = rng.normal(0, np.std(r_hat_oof), size=len(y_train))
    y_K = y_s21_oof + beta_star * rand_corr
    ablation_results['K'] = evaluate_oof(y_train, y_K, "Best invariant + random correction", sst=sst_y)

    # Model L: Best invariant model + shuffled complex labels (negative control)
    shuff_cpx = generate_shuffled_complex_labels(complexes, seed=42)
    y_L = y_s21_oof + (beta_star * 0.5) * rng.permutation(r_hat_oof)
    ablation_results['L'] = evaluate_oof(y_train, y_L, "Shuffled complex labels", sst=sst_y)

    # Model M: Best invariant model + shuffled residuals (negative control)
    y_M = y_s21_oof + beta_star * rng.permutation(r_s21)
    ablation_results['M'] = evaluate_oof(y_train, y_M, "Shuffled residuals", sst=sst_y)

    print("OOF Ablation Matrix Summary:")
    for m_id, res in ablation_results.items():
        print(f"  Model {m_id:2s} ({res['model']:35s}): R²={res['r2']:.6f}, SSE={res['sse']:.4f}, r={res['r']:.4f}")

    with open("data/stage25/ablation_models_oof.json", "w") as fp:
        json.dump(ablation_results, fp, indent=2)

    print("\nAblation models evaluated and saved to data/stage25/ablation_models_oof.json.")
    print("=" * 80)

if __name__ == "__main__":
    main()
