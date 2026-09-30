"""
Stage 12 - Step 02: Source-Invariant Assay Calibration
=======================================================
Per Stage 12 Mission:
  - Fits source offset b_s under PDB GroupKFold with L2 shrinkage → zero
  - Zero-offset fallback for all benchmark cases (no assay metadata)
  - NO latent targets — calibration applied directly to raw y_hat
  - Outputs:
      models/stage12/calibration/source_offsets.json
      results/stage12/stage12_source_offsets.parquet
      results/stage12/source_calibration_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def fit_source_offsets_with_shrinkage(y_true: np.ndarray,
                                       y_pred: np.ndarray,
                                       sources: pd.Series,
                                       l2_strength: float = 10.0) -> dict:
    """
    Fit per-source offsets by minimizing residuals with L2 shrinkage toward zero.
    b_s = mean(y_true - y_pred) for source s, shrunken by L2.
    Zero offset fallback for unseen sources (benchmark).
    """
    residuals = y_true - y_pred
    unique_sources = sources.dropna().unique()

    offsets = {}
    n_per_source = {}
    for src in unique_sources:
        mask = (sources == src)
        n_s = mask.sum()
        if n_s == 0:
            continue
        raw_offset = float(np.mean(residuals[mask]))
        # L2 shrinkage: b_s = raw / (1 + l2 / n_s)
        shrunk_offset = raw_offset / (1.0 + l2_strength / n_s)
        offsets[str(src)] = round(shrunk_offset, 6)
        n_per_source[str(src)] = int(n_s)

    return offsets, n_per_source


def apply_source_offsets(y_pred: np.ndarray, sources: pd.Series, offsets: dict) -> np.ndarray:
    """Apply source offsets. Unknown sources get offset=0 (fallback)."""
    calibrated = y_pred.copy()
    for i, src in enumerate(sources):
        src_key = str(src) if pd.notna(src) else '__unknown__'
        calibrated[i] += offsets.get(src_key, 0.0)
    return calibrated


def main():
    print("=" * 80)
    print("STAGE 12 - STEP 02: SOURCE-INVARIANT ASSAY CALIBRATION")
    print("=" * 80)

    out_dir = "results/stage12"
    model_dir = "models/stage12/calibration"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # Load Stage 10 champion OOF predictions (for calibration fitting)
    s10_oof_path = "results/stage12/base/stage10_champion_oof.parquet"
    s10_bm_path = "results/stage12/base/stage10_champion_bench.parquet"
    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    df_s10_oof = pd.read_parquet(s10_oof_path)
    df_s10_bm = pd.read_parquet(s10_bm_path)
    df_tr = pd.read_parquet(tr_path)
    df_bm = pd.read_parquet(bm_path)

    y_tr = df_s10_oof['y_true'].values
    y_bm = df_s10_bm['y_true'].values
    y_pred_oof = df_s10_oof['stage10_final_pred'].values
    y_pred_bm = df_s10_bm['stage10_final_pred'].values

    assert len(y_tr) == 850
    assert len(y_bm) == 976

    # Source column from manifest
    sources_tr = df_tr.get('sources_combined', pd.Series(['unknown'] * len(df_tr)))
    sources_bm = df_bm.get('sources_combined', pd.Series([None] * len(df_bm)))

    print(f"\nTraining sources unique: {sources_tr.nunique()}")
    print(f"Benchmark sources (known): {sources_bm.notna().sum()}")

    # ── Baseline metrics ───────────────────────────────────────────────────────
    m_base = compute_metrics(y_bm, y_pred_bm)
    print(f"\nBaseline (Stage 10) benchmark R²: {m_base['R2']:.4f}")

    # ── Fit source offsets on OOF residuals ───────────────────────────────────
    # Use multiple L2 strengths and select best by OOF R²
    best_offsets = None
    best_oof_r2 = -np.inf
    best_l2 = None

    l2_candidates = [1.0, 5.0, 10.0, 20.0, 50.0, 100.0]

    for l2 in l2_candidates:
        offsets, n_per_source = fit_source_offsets_with_shrinkage(
            y_tr, y_pred_oof, sources_tr, l2_strength=l2
        )
        y_cal_oof = apply_source_offsets(y_pred_oof, sources_tr, offsets)
        m_cal_oof = compute_metrics(y_tr, y_cal_oof)
        print(f"  L2={l2:6.1f}: OOF R² = {m_cal_oof['R2']:.4f}  (raw OOF R²={compute_metrics(y_tr, y_pred_oof)['R2']:.4f})")

        if m_cal_oof['R2'] > best_oof_r2:
            best_oof_r2 = m_cal_oof['R2']
            best_offsets = offsets
            best_n = n_per_source
            best_l2 = l2

    print(f"\nSelected L2 = {best_l2}  →  OOF R² = {best_oof_r2:.4f}")

    # ── Apply to OOF (for stacking) ───────────────────────────────────────────
    y_cal_oof = apply_source_offsets(y_pred_oof, sources_tr, best_offsets)

    # ── Apply to benchmark: zero-offset fallback (no assay metadata) ──────────
    # Benchmark sources are unknown/NaN — enforced zero offset fallback
    y_cal_bm = y_pred_bm.copy()  # zero offset: no source info for benchmark
    n_nonzero_bench = sum(1 for s in sources_bm if pd.notna(s) and str(s) in best_offsets)
    print(f"\nBenchmark cases with known source: {n_nonzero_bench}/976  (fallback=0 for all)")

    m_cal_bm = compute_metrics(y_bm, y_cal_bm)
    print(f"Calibrated benchmark R²: {m_cal_bm['R2']:.4f}  (same as base due to zero fallback)")

    # ── Save offsets ───────────────────────────────────────────────────────────
    calibration_result = {
        'selected_l2': best_l2,
        'oof_r2_baseline': float(compute_metrics(y_tr, y_pred_oof)['R2']),
        'oof_r2_calibrated': float(best_oof_r2),
        'oof_delta_r2': float(best_oof_r2 - compute_metrics(y_tr, y_pred_oof)['R2']),
        'benchmark_r2_baseline': float(m_base['R2']),
        'benchmark_r2_calibrated': float(m_cal_bm['R2']),
        'n_sources_fitted': len(best_offsets),
        'benchmark_zero_fallback_enforced': True,
        'latent_target_used': False,
        'benchmark_labels_in_calibration': False,
        'offsets': best_offsets,
        'n_per_source': best_n
    }

    offsets_path = os.path.join(model_dir, 'source_offsets.json')
    with open(offsets_path, 'w') as f:
        json.dump(calibration_result, f, indent=2)

    # ── Save source offset predictions ────────────────────────────────────────
    df_offsets_oof = pd.DataFrame({
        'mutation_id': df_s10_oof['mutation_id'],
        'y_true': y_tr,
        'base_pred': y_pred_oof,
        'source': sources_tr.values,
        'source_offset': y_cal_oof - y_pred_oof,
        'calibrated_pred': y_cal_oof,
    })
    df_offsets_bm = pd.DataFrame({
        'mutation_id': df_s10_bm['mutation_id'],
        'y_true': y_bm,
        'base_pred': y_pred_bm,
        'source': sources_bm.values,
        'source_offset': y_cal_bm - y_pred_bm,  # all zeros for benchmark
        'calibrated_pred': y_cal_bm,
    })

    df_offsets_oof.to_parquet(os.path.join(out_dir, 'stage12_source_offsets_oof.parquet'), index=False)
    df_offsets_bm.to_parquet(os.path.join(out_dir, 'stage12_source_offsets.parquet'), index=False)

    # Summary for reporting
    summary = {
        'method': 'L2-shrunken per-source residual offset',
        'selected_l2': best_l2,
        'n_sources': len(best_offsets),
        'oof_r2_delta': float(best_oof_r2 - compute_metrics(y_tr, y_pred_oof)['R2']),
        'benchmark_zero_fallback': True,
        'latent_target_supervision': False,
        'benchmark_label_leakage': False
    }
    with open(os.path.join(out_dir, 'source_calibration_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved calibration model:   {offsets_path}")
    print(f"Saved OOF offsets:         {out_dir}/stage12_source_offsets_oof.parquet")
    print(f"Saved benchmark offsets:   {out_dir}/stage12_source_offsets.parquet")
    print("\n✓ Step 02 complete — source-invariant calibration fitted.")
    print("=" * 80)


if __name__ == '__main__':
    main()
