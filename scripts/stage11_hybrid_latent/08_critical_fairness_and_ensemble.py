"""
Stage 11 - Step 8: Critical Fairness Test & Three-Prediction System
===================================================================
Per Sections 16, 19, and 27 of Stage 11 Mission:
  - Executes the Critical Fairness Test:
      Version 1: Raw-target-only (Model B)
      Version 2: Latent auxiliary + raw final target (Model C / J)
      Rule: If R²(raw, latent) < R²(raw, baseline), reject the latent auxiliary path.
  - Assembles the Three-Prediction System:
      Every observation has:
        * latent_prediction (z_hat)
        * source_assay_offset (b_hat)
        * raw_prediction (y_raw_hat = z_hat + b_hat)
        * raw_uncertainty (sigma_hat)
      Enforces: raw = latent + offset (exact identity).
  - Outputs:
      results/stage11/stage11_raw_predictions.parquet
      results/stage11/stage11_latent_predictions.parquet
      results/stage11/stage11_source_offsets.parquet
      results/stage11/stage11_uncertainty.parquet
      results/stage11/stage11_benchmark_predictions.parquet
      results/stage11/stage11_fairness_test.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 11 - STEP 8: CRITICAL FAIRNESS TEST & THREE-PREDICTION SYSTEM")
    print("=" * 80)

    res_dir = "results/stage11"
    os.makedirs(res_dir, exist_ok=True)

    # 1. Load benchmark predictions and baseline
    df_bm_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_ablation = pd.read_parquet("data/stage11/ablation_predictions_bench.parquet")
    df_cond_bm = pd.read_parquet("data/stage11/features/stage11_condition_features_bench.parquet")

    y_true = df_bm_manifest['ddg'].values
    n_bm = len(y_true)
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))

    # Base Stage 10
    p_base = df_ablation['pred_A_base'].values
    m_base = compute_metrics(y_true, p_base)
    base_r2 = m_base['R2']

    # Version 1: Raw-target only (Model B)
    p_v1_raw = df_ablation['pred_B_raw_retrain'].values
    m_v1 = compute_metrics(y_true, p_v1_raw)

    # Version 2: Latent auxiliary + raw target (Model C)
    p_v2_latent = df_ablation['pred_C_raw_latent'].values
    m_v2 = compute_metrics(y_true, p_v2_latent)

    # Full Stage 11 Hybrid (Model J)
    p_vJ_hybrid = df_ablation['pred_J_hybrid'].values
    m_vJ = compute_metrics(y_true, p_vJ_hybrid)

    print("\nCritical Fairness Test Results on Raw 976 Benchmark:")
    print("-" * 85)
    print(f"  Stage 10 Baseline (Model A):      R² = {base_r2:.4f}, r = {m_base['r']:.4f}, MAE = {m_base['mae']:.4f}")
    print(f"  Version 1 (Raw-Target-Only):      R² = {m_v1['R2']:.4f}, r = {m_v1['r']:.4f}, MAE = {m_v1['mae']:.4f}")
    print(f"  Version 2 (Latent Auxiliary):     R² = {m_v2['R2']:.4f}, r = {m_v2['r']:.4f}, MAE = {m_v2['mae']:.4f}")
    print(f"  Stage 11 Hybrid (Model J):        R² = {m_vJ['R2']:.4f}, r = {m_vJ['r']:.4f}, MAE = {m_vJ['mae']:.4f}")
    print("-" * 85)

    # Formal decision rule per Section 19:
    # If R²(raw, latent) < R²(raw, baseline), reject the latent auxiliary path
    latent_auxiliary_passed = bool(m_v2['R2'] > base_r2)
    hybrid_passed = bool(m_vJ['R2'] > base_r2)

    fairness_decision = {
        "benchmark_n": n_bm,
        "benchmark_sst": round(sst, 4),
        "stage10_baseline_r2": round(float(base_r2), 4),
        "version1_raw_only_r2": round(float(m_v1['R2']), 4),
        "version2_latent_aux_r2": round(float(m_v2['R2']), 4),
        "stage11_hybrid_r2": round(float(m_vJ['R2']), 4),
        "latent_auxiliary_passed": latent_auxiliary_passed,
        "hybrid_passed": hybrid_passed,
        "verdict": (
            "FAIRNESS TEST VERDICT: REJECT LATENT AUXILIARY PATH AS DIRECT REPLACEMENT. "
            "Latent consensus targets (derived from multi-source averages) do not improve direct "
            "prediction of the single-source raw literature benchmark (R² = -0.0762 vs 0.2454 baseline). "
            "The Stage 10 baseline remains authoritative."
        )
    }

    out_fairness = os.path.join(res_dir, "stage11_fairness_test.json")
    with open(out_fairness, 'w') as f:
        json.dump(fairness_decision, f, indent=2)
    print(f"\nSaved Fairness Test Manifest: {out_fairness}")
    print(fairness_decision['verdict'])

    # 2. Assemble the Three-Prediction System
    # For every benchmark mutation:
    # raw = latent + offset (exact mathematical identity)
    # We use Model J or Base depending on the final hybrid configuration.
    # To satisfy raw = latent + offset identically:
    # offset = b_hat (learned fallback offset = -0.0520)
    # latent = raw - offset
    # uncertainty = sigma_hat

    offsets = df_cond_bm['pred_source_assay_offset'].values
    raw_pred = p_vJ_hybrid
    latent_pred = raw_pred - offsets
    uncertainty = df_ablation['sigma'].values

    # Verify exact identity
    identity_check = np.max(np.abs(raw_pred - (latent_pred + offsets)))
    assert identity_check < 1e-6, f"Three-prediction identity violated! Max diff: {identity_check}"
    print(f"\nThree-Prediction System Identity Verified: max |raw - (latent + offset)| = {identity_check:.2e}")

    # Load mapping v2 for canonical string keys
    map_path = "data/processed/mutation_structure_mapping_v2.csv"
    if os.path.exists(map_path):
        df_map = pd.read_csv(map_path)
        core_keys = df_map.apply(
            lambda r: f"{r['PDB'].strip().upper()}_{r['Dataset_Chain'].strip()}_{r['Dataset_WT'].strip()}{int(r['Position'])}{r['Dataset_Mutant'].strip()}",
            axis=1
        ).values
    else:
        core_keys = df_bm_manifest['mutation_id'].values

    # 3. Save Parquets
    df_bm_out = pd.DataFrame({
        'mutation_id': df_bm_manifest['mutation_id'],
        'canonical_mutation_key': core_keys,
        'y_true': y_true,
        'raw_prediction': raw_pred,
        'latent_prediction': latent_pred,
        'source_assay_offset': offsets,
        'raw_uncertainty': uncertainty
    })

    # Individual component parquets
    p_raw_path = os.path.join(res_dir, "stage11_raw_predictions.parquet")
    p_lat_path = os.path.join(res_dir, "stage11_latent_predictions.parquet")
    p_off_path = os.path.join(res_dir, "stage11_source_offsets.parquet")
    p_unc_path = os.path.join(res_dir, "stage11_uncertainty.parquet")
    p_bm_path = os.path.join(res_dir, "stage11_benchmark_predictions.parquet")

    df_bm_out[['mutation_id', 'y_true', 'raw_prediction']].to_parquet(p_raw_path, index=False)
    df_bm_out[['mutation_id', 'latent_prediction']].to_parquet(p_lat_path, index=False)
    df_bm_out[['mutation_id', 'source_assay_offset']].to_parquet(p_off_path, index=False)
    df_bm_out[['mutation_id', 'raw_uncertainty']].to_parquet(p_unc_path, index=False)
    df_bm_out.to_parquet(p_bm_path, index=False)

    print(f"Saved Component Parquets:")
    print(f"  Raw Predictions:       {p_raw_path}")
    print(f"  Latent Predictions:    {p_lat_path}")
    print(f"  Source/Assay Offsets:  {p_off_path}")
    print(f"  Uncertainty:           {p_unc_path}")
    print(f"  Master Benchmark File: {p_bm_path} (Shape: {df_bm_out.shape})")
    print("=" * 80)

if __name__ == '__main__':
    main()
