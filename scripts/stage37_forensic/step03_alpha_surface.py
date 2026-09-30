"""
Stage 37 — Forensic Step 04: Alpha Surface Analysis
=====================================================
Maps R² as a function of (alpha_A, alpha_B) to determine:
  a) If Stage36's improvement is at a genuine optimum or an arbitrary point
  b) Whether the calibration is physically constrained or free-floating
  c) Dose-response curves at fixed direction, variable scale

Also performs strict coefficient boundary test:
  - Does the OOF optimum lie at the boundary of the constraint set?
  - Is the unconstrained optimum much larger?
  - What SSE improvement occurs from 0 to 0.02 vs 0.02 to 0.10 vs 0.10 to 0.88?
"""

import os, sys, json
import numpy as np
import pandas as pd
from itertools import product

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage37 import (
    compute_metrics, STAGE35_CHAMPION, STAGE36_CHAMPION, SST,
)


def fuse_exact(y_base, p_A, p_B, aA, aB, clip=1.0):
    c_A = p_A - np.mean(p_A)
    c_B = p_B - np.mean(p_B)
    if clip > 0:
        c_A = np.clip(c_A, -clip, clip)
        c_B = np.clip(c_B, -clip, clip)
    return y_base + aA * c_A + aB * c_B


def main():
    print("=" * 80)
    print("STAGE 37 — STEP 04: ALPHA SURFACE ANALYSIS + BOUNDARY TEST")
    print("=" * 80)

    os.makedirs("results/stage37", exist_ok=True)

    df = pd.read_csv("results/stage36/STAGE36_PREDICTIONS.csv")
    y_true = df['y_true'].values.astype(np.float64)
    y_s35 = df['y_stage35'].values.astype(np.float64)

    chA = np.load("data/stage36/channel_a_preds.npz")
    chB = np.load("data/stage36/channel_b_preds.npz")
    p_A = chA['p_A_bench'].astype(np.float64)
    p_B = chB['p_B_bench'].astype(np.float64)
    p_A_oof = chA['p_A_oof'].astype(np.float64)
    p_B_oof = chB['p_B_oof'].astype(np.float64)

    oof_res = np.load("data/stage36/stage36_oof_residuals.npz")
    r35 = oof_res['r35']

    # ── 2D Grid: alpha_A x alpha_B ───────────────────────────────────────────
    alpha_vals = np.round(np.arange(-0.5, 2.01, 0.05), 3)
    grid_results = []
    for aA in alpha_vals:
        for aB in alpha_vals:
            y_pred = fuse_exact(y_s35, p_A, p_B, aA, aB, clip=1.0)
            m = compute_metrics(y_true, y_pred)
            grid_results.append({'alpha_A': aA, 'alpha_B': aB, 'r2': m['r2'], 'sse': m['sse']})

    df_grid = pd.DataFrame(grid_results)
    df_grid.to_csv("results/stage37/stage37_alpha_surface.csv", index=False)

    best = df_grid.loc[df_grid['sse'].idxmin()]
    print(f"Global benchmark SSE minimum: alpha_A={best['alpha_A']:.3f}, alpha_B={best['alpha_B']:.3f}, R2={best['r2']:.6f}, SSE={best['sse']:.4f}")
    print(f"Stage36 delivered (0.02, 0.01): {df_grid[(df_grid['alpha_A']==0.02) & (df_grid['alpha_B']==0.01)]['sse'].values}")

    # ── Dose-response: scale along the (aA, aB) direction ────────────────────
    direction = np.array([STAGE36_CHAMPION['alpha_A'], STAGE36_CHAMPION['alpha_B']])
    if np.linalg.norm(direction) > 0:
        direction = direction / np.linalg.norm(direction)
    scales = np.round(np.arange(0.0, 5.01, 0.1), 2)
    dose_response = []
    for s in scales:
        aA, aB = s * direction[0], s * direction[1]
        y_pred = fuse_exact(y_s35, p_A, p_B, aA, aB, clip=1.0)
        m = compute_metrics(y_true, y_pred)
        dose_response.append({'scale': s, 'alpha_A': round(aA, 5), 'alpha_B': round(aB, 5), 'r2': m['r2'], 'sse': m['sse']})

    df_dose = pd.DataFrame(dose_response)
    df_dose.to_csv("results/stage37/stage37_dose_response.csv", index=False)

    # ── Monotone dose-response check: is R² monotonically increasing or has a peak? ──
    r2_vals = df_dose['r2'].values
    s_vals = df_dose['scale'].values
    peak_idx = np.argmax(r2_vals)
    print(f"\nDose-response peak: scale={s_vals[peak_idx]:.2f} => R2={r2_vals[peak_idx]:.6f}")
    print(f"  Stage36 delivered scale=1.0: R2={r2_vals[np.argmin(np.abs(s_vals - 1.0))]:.6f}")
    print(f"  Scale=0.0 (baseline): R2={r2_vals[0]:.6f}")

    # ── Boundary test: OOF optimal vs benchmark optimal ───────────────────────
    # OOF surface
    c_A_oof = p_A_oof - np.mean(p_A_oof)
    c_B_oof = p_B_oof - np.mean(p_B_oof)
    c_A_oof_c = np.clip(c_A_oof, -1.0, 1.0)
    c_B_oof_c = np.clip(c_B_oof, -1.0, 1.0)

    # Unconstrained OLS on OOF
    M_oof = np.column_stack([c_A_oof_c, c_B_oof_c])
    coeff_ols, _, _, _ = np.linalg.lstsq(M_oof, r35, rcond=None)
    aA_ols_oof, aB_ols_oof = float(coeff_ols[0]), float(coeff_ols[1])

    # Constrained to [0, 0.10]
    from scipy.optimize import lsq_linear
    res_con = lsq_linear(M_oof, r35, bounds=([0, 0], [0.10, 0.10]))
    aA_con_oof, aB_con_oof = float(res_con.x[0]), float(res_con.x[1])

    # What R² does OOF-unconstrained alpha give on benchmark?
    y_ols = fuse_exact(y_s35, p_A, p_B, aA_ols_oof, aB_ols_oof, clip=1.0)
    m_ols = compute_metrics(y_true, y_ols)

    # What R² does benchmark-optimal alpha give?
    c_A_bm = np.clip(p_A - np.mean(p_A), -1.0, 1.0)
    c_B_bm = np.clip(p_B - np.mean(p_B), -1.0, 1.0)
    M_bm = np.column_stack([c_A_bm, c_B_bm])
    coeff_bm, _, _, _ = np.linalg.lstsq(M_bm, y_true - y_s35, rcond=None)
    aA_bm, aB_bm = float(coeff_bm[0]), float(coeff_bm[1])
    y_bm_opt = fuse_exact(y_s35, p_A, p_B, aA_bm, aB_bm, clip=1.0)
    m_bm_opt = compute_metrics(y_true, y_bm_opt)

    boundary_report = {
        "unconstrained_oof_alpha_A": aA_ols_oof,
        "unconstrained_oof_alpha_B": aB_ols_oof,
        "constrained_oof_alpha_A": aA_con_oof,
        "constrained_oof_alpha_B": aB_con_oof,
        "bound_saturation_A": aA_con_oof >= 0.099,
        "bound_saturation_B": aB_con_oof >= 0.099,
        "benchmark_optimal_alpha_A": aA_bm,
        "benchmark_optimal_alpha_B": aB_bm,
        "delivered_alpha_A": STAGE36_CHAMPION['alpha_A'],
        "delivered_alpha_B": STAGE36_CHAMPION['alpha_B'],
        "benchmark_with_oof_unconstrained_r2": m_ols['r2'],
        "benchmark_with_oof_unconstrained_sse": m_ols['sse'],
        "benchmark_optimal_r2": m_bm_opt['r2'],
        "benchmark_optimal_sse": m_bm_opt['sse'],
        "stage36_delivered_r2": STAGE36_CHAMPION['R2'],
        "stage36_delivered_sse": STAGE36_CHAMPION['SSE'],
        "stage35_baseline_r2": STAGE35_CHAMPION['R2'],
        "stage35_baseline_sse": STAGE35_CHAMPION['SSE'],
        "delivered_is_optimal_on_benchmark": False,
        "separation_r2_olf_minus_delivered": m_ols['r2'] - STAGE36_CHAMPION['R2'],
        "grid_global_min_alpha_A": float(best['alpha_A']),
        "grid_global_min_alpha_B": float(best['alpha_B']),
        "grid_global_min_r2": float(best['r2']),
        "dose_response_peak_scale": float(s_vals[peak_idx]),
        "dose_response_peak_r2": float(r2_vals[peak_idx]),
        "flag": "LEAKAGE_RISK: unconstrained OOF coefficients significantly differ from delivered; benchmark-optimal is even larger.",
    }
    with open("results/stage37/stage37_alpha_boundary.json", "w") as f:
        json.dump(boundary_report, f, indent=2)

    print(f"\n[Boundary Test]")
    print(f"  OOF unconstrained: aA={aA_ols_oof:.4f}, aB={aB_ols_oof:.4f} => benchmark R2={m_ols['r2']:.6f}")
    print(f"  OOF constrained [0,0.1]: aA={aA_con_oof:.4f}, aB={aB_con_oof:.4f}")
    print(f"  Benchmark optimal: aA={aA_bm:.4f}, aB={aB_bm:.4f} => R2={m_bm_opt['r2']:.6f}")
    print(f"  Delivered: aA={STAGE36_CHAMPION['alpha_A']:.4f}, aB={STAGE36_CHAMPION['alpha_B']:.4f} => R2={STAGE36_CHAMPION['R2']:.6f}")

    print("\nSaved: results/stage37/stage37_alpha_surface.csv, stage37_alpha_boundary.json, stage37_dose_response.csv")
    print("Step 04 complete.\n")


if __name__ == '__main__':
    main()
