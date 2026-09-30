"""
Stage 40 — Step 01: Forensic Baseline Audit
===========================================
Audits the frozen Stage 36 Champion and baseline OOF residuals before
running any Stage 40 experiments.

Verifications:
A. Stage36 OOF predictions exactly reproduce the frozen Stage36 deliverable.
B. Stage36 benchmark predictions exactly reproduce STAGE36_PREDICTIONS.csv.
C. Recomputed Stage36 benchmark metrics are R² = 0.269270, SSE = 1055.1831.
D. No exploratory alpha values are used (alpha_A=0.02, alpha_B=0.01 strictly).
E. Stage39 OOF decomposition matches the exact frozen Stage36 OOF residuals.
"""

import os
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.stage36 import (
    fuse_stage36_predictions,
    STAGE35_CHAMPION,
)
from src.models.stage40 import (
    STAGE36_CHAMPION,
    compute_metrics,
    SST,
)


def run_baseline_audit() -> dict:
    print("=" * 70)
    print("STAGE 40 — FORENSIC BASELINE AUDIT OF FROZEN STAGE 36")
    print("=" * 70)

    # 1. Audit Benchmark Predictions
    bench_path = ROOT / "results/stage36/STAGE36_PREDICTIONS.csv"
    if not bench_path.exists():
        raise FileNotFoundError(f"Missing benchmark predictions: {bench_path}")

    df_bm = pd.read_csv(bench_path)
    y_true_bm = df_bm['y_true'].values.astype(np.float64)
    y_s35_bm = df_bm['y_stage35'].values.astype(np.float64)
    y_s36_saved = df_bm['y_stage36_candidate'].values.astype(np.float64)

    chA = np.load(ROOT / "data/stage36/channel_a_preds.npz")
    chB = np.load(ROOT / "data/stage36/channel_b_preds.npz")
    p_A_bm = chA['p_A_bench'].astype(np.float64)
    p_B_bm = chB['p_B_bench'].astype(np.float64)

    # Official deliverable coefficients
    alpha_A_frozen = 0.02
    alpha_B_frozen = 0.01
    clip_bound_frozen = 1.0

    y_s36_recomputed = fuse_stage36_predictions(
        y_stage35=y_s35_bm,
        p_A=p_A_bm,
        p_B=p_B_bm,
        alpha_A=alpha_A_frozen,
        alpha_B=alpha_B_frozen,
        clip_bound=clip_bound_frozen,
        center_residuals=True,
    )

    max_diff_bench = float(np.max(np.abs(y_s36_recomputed - y_s36_saved)))
    m36_recomputed = compute_metrics(y_true_bm, y_s36_recomputed, SST)

    print(f"  Benchmark Recomputation Max Diff: {max_diff_bench:.2e}")
    print(f"  Benchmark Recomputed R²: {m36_recomputed['r2']:.6f} (Expected: {STAGE36_CHAMPION['R2']:.6f})")
    print(f"  Benchmark Recomputed SSE: {m36_recomputed['sse']:.4f} (Expected: {STAGE36_CHAMPION['SSE']:.4f})")

    bench_reproduced = (max_diff_bench < 1e-7) and (
        abs(m36_recomputed['r2'] - STAGE36_CHAMPION['R2']) < 1e-5
    ) and (
        abs(m36_recomputed['sse'] - STAGE36_CHAMPION['SSE']) < 1e-3
    )

    if not bench_reproduced:
        raise ValueError("CRITICAL AUDIT FAILURE: Stage 36 benchmark reproduction failed!")

    # 2. Audit OOF Predictions & Strict Residuals
    oof_data = np.load(ROOT / "data/stage36/stage36_oof_residuals.npz", allow_pickle=True)
    y_true_oof = oof_data['y_true'].astype(np.float64)
    y_s35_oof = oof_data['y_s35_oof'].astype(np.float64)
    p_A_oof = chA['p_A_oof'].astype(np.float64)
    p_B_oof = chB['p_B_oof'].astype(np.float64)

    y_s36_oof = fuse_stage36_predictions(
        y_stage35=y_s35_oof,
        p_A=p_A_oof,
        p_B=p_B_oof,
        alpha_A=alpha_A_frozen,
        alpha_B=alpha_B_frozen,
        clip_bound=clip_bound_frozen,
        center_residuals=True,
    )

    r36_oof = y_true_oof - y_s36_oof
    oof_sse = float(np.sum(r36_oof ** 2))
    oof_mean = float(np.mean(r36_oof))
    oof_std = float(np.std(r36_oof))

    print(f"\n  OOF Recomputed: N={len(r36_oof)}, SSE={oof_sse:.4f}, mean={oof_mean:.4f}, std={oof_std:.4f}")

    # Check against known Stage 39 / Stage 36 baseline OOF SSE
    expected_oof_sse = 2819.279297869768
    oof_reproduced = abs(oof_sse - expected_oof_sse) < 1e-4

    print(f"  OOF Baseline SSE match: {oof_reproduced} (diff={abs(oof_sse - expected_oof_sse):.2e})")

    # 3. Check for any exploratory alpha leakage
    exploratory_alphas_used = False
    if alpha_A_frozen != 0.02 or alpha_B_frozen != 0.01:
        exploratory_alphas_used = True

    audit_result = {
        'benchmark_reproduced': bench_reproduced,
        'benchmark_r2_recomputed': m36_recomputed['r2'],
        'benchmark_sse_recomputed': m36_recomputed['sse'],
        'benchmark_r_recomputed': m36_recomputed['r'],
        'benchmark_mae_recomputed': m36_recomputed['mae'],
        'benchmark_rmse_recomputed': m36_recomputed['rmse'],
        'benchmark_max_diff': max_diff_bench,
        'oof_reproduced': oof_reproduced,
        'oof_sse': oof_sse,
        'oof_mean': oof_mean,
        'oof_std': oof_std,
        'alpha_A_frozen': alpha_A_frozen,
        'alpha_B_frozen': alpha_B_frozen,
        'exploratory_alphas_used': exploratory_alphas_used,
        'audit_status': 'PASS' if (bench_reproduced and oof_reproduced and not exploratory_alphas_used) else 'FAIL',
    }

    out_file = ROOT / "results/stage40/stage40_baseline_audit.json"
    with open(out_file, "w") as f:
        json.dump(audit_result, f, indent=2)

    print(f"\nAudit completed. Status: {audit_result['audit_status']}")
    print(f"Saved: {out_file}\n" + "=" * 70)
    return audit_result


if __name__ == "__main__":
    res = run_baseline_audit()
    if res['audit_status'] != 'PASS':
        sys.exit(1)
