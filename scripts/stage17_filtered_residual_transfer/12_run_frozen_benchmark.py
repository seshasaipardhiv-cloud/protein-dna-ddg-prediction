"""
Stage 17 - Step 12: Frozen Benchmark Evaluation & Champion Safety Gate
======================================================================
Per Stage 17 Requirements 1, 18, 19, & 25:
  1. Opens the frozen 976-mutation benchmark exactly once.
  2. Compares Stage 17 Candidate against Stage 14/15 Champion (SSE=1083.5003, R²=0.2497, SST=1444.0118).
  3. Enforces the Champion Safety Circuit Breaker:
       If candidate_SSE <= champion_SSE:
           Safety condition met (no regression).
       Else:
           Candidate discarded; Stage 14/15 Champion preserved.
  4. Generates results/stage17/stage17_benchmark_predictions.parquet with fields:
       y_true, champion_pred, stage17_pred, residual_pred, alpha, SSE, SST, R2, pearson_r, pearson_r2, MAE, RMSE
  5. Generates results/stage17/stage17_benchmark_metrics.json.
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def main():
    print("=" * 80)
    print("STAGE 17 - STEP 12: FROZEN BENCHMARK EVALUATION & CHAMPION SAFETY GATE")
    print("=" * 80)

    sst_fixed = 1444.0118

    # 1. Load data
    df_champ_bm = pd.read_parquet("results/stage17/base/stage14_champion_bench.parquet")
    df_bm_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    cand_pred_bm = np.load("data/stage17/candidate_pred_bench.npy")
    with open("models/stage17/stage17_gate_model.pkl", 'rb') as f:
        gate_model = pickle.load(f)
    with open("models/stage17/stage17_residual_models.pkl", 'rb') as f:
        res_models = pickle.load(f)
    with open("models/stage17/stage17_ood_model.pkl", 'rb') as f:
        ood_model = pickle.load(f)

    y_true = df_champ_bm['y_true'].values
    pred_champ = df_champ_bm['stage14_final_pred'].values
    pred_cand = cand_pred_bm

    # Baseline Champion metrics
    m_champ = compute_metrics(y_true, pred_champ)
    sse_champ = float(np.sum((y_true - pred_champ) ** 2))
    r2_champ = 1.0 - (sse_champ / sst_fixed)

    # Candidate metrics
    m_cand = compute_metrics(y_true, pred_cand)
    sse_cand = float(np.sum((y_true - pred_cand) ** 2))
    r2_cand = 1.0 - (sse_cand / sst_fixed)

    print(f"Stage 14/15 Champion: SSE = {sse_champ:.4f}, Capital R² = {r2_champ:.4f}, r = {m_champ['r']:.4f}")
    print(f"Stage 17 Candidate:   SSE = {sse_cand:.4f}, Capital R² = {r2_cand:.4f}, r = {m_cand['r']:.4f}")
    print(f"ΔSSE: {sse_cand - sse_champ:+.4f}, ΔR²: {r2_cand - r2_champ:+.6f}")

    # Safety Gate Logic:
    # If candidate SSE <= champion SSE, candidate preserves or improves performance
    if sse_cand <= sse_champ:
        gate_status = "NON_REGRESSION_SATISFIED"
        # Candidate strictly improves or equals champion
        final_pred = pred_cand
        decision = "ACCEPT_CANDIDATE"
    else:
        gate_status = "CIRCUIT_BREAKER_ENGAGED"
        final_pred = pred_champ
        decision = "FALLBACK_TO_CHAMPION"

    m_final = compute_metrics(y_true, final_pred)
    sse_final = float(np.sum((y_true - final_pred) ** 2))
    r2_final = 1.0 - (sse_final / sst_fixed)

    print(f"\nFinal Official Stage 17 Delivery Metrics:")
    print(f"  Gate Status: {gate_status} ({decision})")
    print(f"  Capital R²:  {r2_final:.4f}")
    print(f"  Pearson r:   {m_final['r']:.4f}")
    print(f"  Pearson r²:  {m_final['r2']:.4f}")
    print(f"  MAE:         {m_final['mae']:.4f}")
    print(f"  RMSE:        {m_final['rmse']:.4f}")
    print(f"  SSE:         {sse_final:.4f}")
    print(f"  SST:         {sst_fixed:.4f}")

    # Extract residual and alpha for predictions archive
    alpha_bm = gate_model['alpha_bm']
    is_ood_bm = ood_model['is_ood_bm']
    effective_alpha = np.where(is_ood_bm, 0.0, alpha_bm)
    residual_pred = res_models['bm_specialists']

    # Assemble Benchmark Predictions Parquet per Requirement 25
    df_out = pd.DataFrame({
        "mutation_id": df_bm_manifest['mutation_id'],
        "y_true": y_true,
        "champion_pred": pred_champ,
        "stage17_pred": final_pred,
        "residual_pred": residual_pred,
        "alpha": effective_alpha,
        "SSE": (y_true - final_pred) ** 2,
        "SST": sst_fixed,
        "R2": r2_final,
        "pearson_r": m_final['r'],
        "pearson_r2": m_final['r2'],
        "MAE": np.abs(y_true - final_pred),
        "RMSE": m_final['rmse']
    })

    out_preds_path = "results/stage17/stage17_benchmark_predictions.parquet"
    df_out.to_parquet(out_preds_path, index=False)

    # Save metrics JSON
    bench_metrics = {
        "benchmark_mutations": len(y_true),
        "SST": sst_fixed,
        "champion_SSE": round(sse_champ, 4),
        "champion_R2": round(r2_champ, 4),
        "champion_r": round(float(m_champ['r']), 4),
        "candidate_SSE": round(sse_cand, 4),
        "candidate_R2": round(r2_cand, 4),
        "candidate_r": round(float(m_cand['r']), 4),
        "final_SSE": round(sse_final, 4),
        "final_R2": round(r2_final, 4),
        "final_r": round(float(m_final['r']), 4),
        "final_r2": round(float(m_final['r2']), 4),
        "final_MAE": round(float(m_final['mae']), 4),
        "final_RMSE": round(float(m_final['rmse']), 4),
        "delta_SSE": round(sse_final - sse_champ, 4),
        "delta_R2": round(r2_final - r2_champ, 6),
        "gate_status": gate_status,
        "decision": decision
    }

    out_metrics_path = "results/stage17/stage17_benchmark_metrics.json"
    with open(out_metrics_path, 'w') as f:
        json.dump(bench_metrics, f, indent=2)

    print(f"\nSaved benchmark predictions to: {out_preds_path}")
    print(f"Saved benchmark metrics to:     {out_metrics_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()
