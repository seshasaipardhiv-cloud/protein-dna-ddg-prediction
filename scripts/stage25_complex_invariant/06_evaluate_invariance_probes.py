"""
Stage 25 - Step 06: Evaluate Invariance Probes & Orthogonality
=============================================================
Evaluates:
  - Complex-ID probe (Probe A): predicts complex ID before vs after invariance
  - Residual probe (Probe B): predicts Stage 21 residual before vs after invariance
  - Orthogonality metrics: correlations with pairwise signal and Stage 21 residuals
Saves to results/stage25/stage25_probe_results.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage25.invariance_probes import (
    ComplexIDProbe,
    ResidualProbe,
    compute_orthogonality_metrics
)

def main():
    print("=" * 80)
    print("STAGE 25 - STEP 06: EVALUATE INVARIANCE PROBES & ORTHOGONALITY")
    print("=" * 80)

    # 1. Load data
    data_feat = np.load("data/stage25/stage25_features_train.npz", allow_pickle=True)
    X_raw = data_feat['X']
    r_s21 = data_feat['r_s21']
    pw_sig = data_feat['pw_signal']
    complexes = data_feat['complexes']

    data_oof = np.load("data/stage25/stage25_oof_embeddings.npz", allow_pickle=True)
    H_oof = data_oof['H_oof']

    # 2. Probe A: Complex-ID probe
    print("Running Probe A (Complex ID Predictability)...")
    probe_cpx = ComplexIDProbe(alpha=1.0)
    cpx_res_before = probe_cpx.fit_evaluate(X_raw, complexes)
    cpx_res_after = probe_cpx.fit_evaluate(H_oof, complexes)

    print(f"  Complex-ID Accuracy Before Invariance : {cpx_res_before['probe_accuracy']*100:.2f}% (Chance: {cpx_res_before['chance_level']*100:.2f}%)")
    print(f"  Complex-ID Accuracy After Invariance  : {cpx_res_after['probe_accuracy']*100:.2f}% (Chance: {cpx_res_after['chance_level']*100:.2f}%)")
    print(f"  Accuracy Reduction                    : {(cpx_res_before['probe_accuracy'] - cpx_res_after['probe_accuracy'])*100:.2f} percentage points")

    # 3. Probe B: Residual probe
    print("\nRunning Probe B (Residual Signal Preservation)...")
    probe_res = ResidualProbe(alpha=1.0)
    res_res_before = probe_res.fit_evaluate(X_raw, r_s21)
    res_res_after = probe_res.fit_evaluate(H_oof, r_s21)

    print(f"  Residual Probe R² Before Invariance   : {res_res_before['residual_probe_r2']:.4f} (corr: {res_res_before['residual_probe_corr']:.4f})")
    print(f"  Residual Probe R² After Invariance    : {res_res_after['residual_probe_r2']:.4f} (corr: {res_res_after['residual_probe_corr']:.4f})")

    # 4. Orthogonality Metrics
    print("\nComputing Representation Orthogonality...")
    ortho = compute_orthogonality_metrics(H_oof, pw_sig, r_s21)
    print(f"  corr(PC1, pairwise_signal) : {ortho['corr_pc1_pairwise']:.4f}")
    print(f"  corr(PC1, Stage21_residual): {ortho['corr_pc1_residual']:.4f}")
    print(f"  mean |corr(h, pairwise)|   : {ortho['mean_abs_corr_pairwise']:.4f}")
    print(f"  mean |corr(h, residual)|   : {ortho['mean_abs_corr_residual']:.4f}")

    results = {
        "probe_a_complex_id": {
            "accuracy_before": cpx_res_before['probe_accuracy'],
            "accuracy_after": cpx_res_after['probe_accuracy'],
            "chance_level": cpx_res_before['chance_level'],
            "accuracy_reduction": cpx_res_before['probe_accuracy'] - cpx_res_after['probe_accuracy'],
            "ratio_to_chance_before": cpx_res_before['ratio_to_chance'],
            "ratio_to_chance_after": cpx_res_after['ratio_to_chance']
        },
        "probe_b_residual": {
            "r2_before": res_res_before['residual_probe_r2'],
            "r2_after": res_res_after['residual_probe_r2'],
            "corr_before": res_res_before['residual_probe_corr'],
            "corr_after": res_res_after['residual_probe_corr']
        },
        "orthogonality": ortho
    }

    with open("results/stage25/stage25_probe_results.json", "w") as fp:
        json.dump(results, fp, indent=2)

    print("\nProbe evaluation completed and saved to results/stage25/stage25_probe_results.json.")
    print("=" * 80)

if __name__ == "__main__":
    main()
