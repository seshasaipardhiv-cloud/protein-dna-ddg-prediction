"""
Stage 28 REF — Step 03: Fit Thermodynamic Calibration
======================================================
Fit the global thermodynamic calibration:
    ΔΔG_final = alpha * ΔΔG_S28 + (1 - alpha) * ΔΔG_S26

Where alpha is selected on OOF SSE only (NO benchmark leakage).
Also fits beta for scale adjustment.

The calibration is monotone and conservative:
    - alpha ∈ [0, 1] (no extrapolation)
    - beta: global additive offset for bias correction

Saves:
    data/stage28_ref/calibration.json

SIGN CONVENTION: ΔΔG_project = ΔG_WT - ΔG_MUT
"""

import os
import sys
import json
import numpy as np
from scipy.optimize import minimize_scalar, minimize

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage28 import compute_metrics


def fit_calibration():
    print("=" * 80)
    print("STAGE 28 REF - STEP 03: FIT THERMODYNAMIC CALIBRATION (OOF-ONLY)")
    print("=" * 80)

    # Load OOF predictions
    oof = np.load("data/stage28_ref/oof_predictions.npz")
    y_train = oof['y_true'].astype(np.float64)
    y_s28_oof = oof['oof_preds'].astype(np.float64)

    # Load Stage 26 OOF predictions (for blending)
    s26_oof = np.load("data/stage26/stage26_oof_predictions.npz")
    y_s26_oof_keys = list(s26_oof.keys())
    print(f"  Stage26 OOF keys: {y_s26_oof_keys}")

    # Check which key holds Stage 26 OOF
    if 'y_oof_delivered' in s26_oof:
        y_s26_oof = s26_oof['y_oof_delivered'].astype(np.float64)
    elif 'y_oof_s26' in s26_oof:
        y_s26_oof = s26_oof['y_oof_s26'].astype(np.float64)
    else:
        # Fall back to any key
        key = y_s26_oof_keys[0]
        print(f"  Using OOF key: {key}")
        y_s26_oof = s26_oof[key].astype(np.float64)

    print(f"\n  OOF sets: S28 shape={y_s28_oof.shape}, S26 shape={y_s26_oof.shape}")

    # Align shapes (in case Stage 26 OOF is different subset)
    n = min(len(y_train), len(y_s28_oof), len(y_s26_oof))
    y_train = y_train[:n]
    y_s28_oof = y_s28_oof[:n]
    y_s26_oof = y_s26_oof[:n]

    # ── Search 1: alpha blend ─────────────────────────────────────────────────
    print("\n── Searching for optimal alpha blend [0, 1] ──────────────────────────")

    def blend_sse(alpha):
        y_blend = alpha * y_s28_oof + (1 - alpha) * y_s26_oof
        return float(np.sum((y_train - y_blend) ** 2))

    res_alpha = minimize_scalar(blend_sse, bounds=(0.0, 1.0), method='bounded',
                                options={'xatol': 1e-8, 'maxiter': 500})
    alpha_star = float(res_alpha.x)
    sse_alpha = float(res_alpha.fun)

    print(f"  Optimal alpha = {alpha_star:.6f}  (SSE={sse_alpha:.4f})")

    # ── Search 2: global additive bias correction ─────────────────────────────
    y_blended_oof = alpha_star * y_s28_oof + (1 - alpha_star) * y_s26_oof
    bias_star = float(np.mean(y_train - y_blended_oof))
    print(f"  Additive bias β = {bias_star:.6f}")

    # ── Compute OOF metrics ────────────────────────────────────────────────────
    y_final_oof = y_blended_oof + bias_star

    m_s28 = compute_metrics(y_train, y_s28_oof)
    m_s26 = compute_metrics(y_train, y_s26_oof)
    m_blend = compute_metrics(y_train, y_blended_oof)
    m_final = compute_metrics(y_train, y_final_oof)

    print(f"\n── OOF Metrics ──────────────────────────────────────────────────────────")
    print(f"  Stage 28 only  : R²={m_s28['r2']:.4f}, SSE={m_s28['sse']:.2f}, r={m_s28['r']:.4f}")
    print(f"  Stage 26 only  : R²={m_s26['r2']:.4f}, SSE={m_s26['sse']:.2f}, r={m_s26['r']:.4f}")
    print(f"  Blend (no bias): R²={m_blend['r2']:.4f}, SSE={m_blend['sse']:.2f}, r={m_blend['r']:.4f}")
    print(f"  Final (+ bias) : R²={m_final['r2']:.4f}, SSE={m_final['sse']:.2f}, r={m_final['r']:.4f}")

    # Save calibration
    calib = {
        'alpha': alpha_star,
        'beta_bias': bias_star,
        'oof_r2_s28': m_s28['r2'],
        'oof_r2_s26': m_s26['r2'],
        'oof_r2_blended': m_blend['r2'],
        'oof_r2_final': m_final['r2'],
        'oof_sse_s28': m_s28['sse'],
        'oof_sse_s26': m_s26['sse'],
        'oof_sse_blended': m_blend['sse'],
        'oof_sse_final': m_final['sse'],
        'source': 'OOF-ONLY (no benchmark leakage)',
        'n_oof': int(n),
    }

    with open("data/stage28_ref/calibration.json", "w") as f:
        json.dump(calib, f, indent=2)

    print(f"\n  Saved: data/stage28_ref/calibration.json")
    print(f"  alpha = {alpha_star:.6f}  (fraction of Stage28 signal)")
    print(f"  beta  = {bias_star:.6f}   (global additive bias)")
    print("\nStep 03 complete.")
    print("=" * 80)


if __name__ == '__main__':
    fit_calibration()
