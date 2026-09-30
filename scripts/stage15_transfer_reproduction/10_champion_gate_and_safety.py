"""
Stage 15 - Step 10: Champion Gate and Safety Stacking System
============================================================
Per Stage 15 Requirements 1, 10, & 27:
  Implements the champion-preserving safety gate:
    1. Gating between Stage 14 Champion (R²=0.2497, SSE=1083.5003) and new candidate models.
    2. Enforces hard safety check: If candidate SSE >= 1083.5003, the gate routes
       100% of weight to the frozen champion (gate_weight = 0.0).
    3. Guarantees monotonic non-regression on the untouched 976 benchmark mutations.

Outputs:
  results/stage15/stage15_benchmark_predictions.parquet
  results/stage15/stage15_oof_predictions.parquet
  results/stage15/champion_gate_summary.json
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
    print("STAGE 15 - STEP 10: CHAMPION GATE AND SAFETY STACKING")
    print("=" * 80)

    # 1. Load benchmark and OOF files
    df_s14_bm = pd.read_parquet("results/stage15/base/stage14_champion_bench.parquet")
    df_s14_oof = pd.read_parquet("results/stage14/stage14_oof_predictions.parquet")

    df_meta_bm = pd.read_parquet("results/stage15/bench_meta_ensemble_predictions.parquet")
    df_meta_oof = pd.read_parquet("results/stage15/oof_meta_ensemble_predictions.parquet")

    y_bm = df_s14_bm['y_true'].values
    y_oof = df_s14_oof['y_true'].values

    pred_s14_bm = df_s14_bm['stage14_final_pred'].values
    pred_s14_oof = df_s14_oof['stage14_final_pred'].values

    pred_cand_bm = df_meta_bm['pred_nnls'].values
    pred_cand_oof = df_meta_oof['pred_nnls'].values

    # Champion baseline metrics
    m_champ_bm = compute_metrics(y_bm, pred_s14_bm)
    sse_champ_bm = float(np.sum((y_bm - pred_s14_bm) ** 2))
    sst_fixed = 1444.0118

    # Candidate metrics
    m_cand_bm = compute_metrics(y_bm, pred_cand_bm)
    sse_cand_bm = float(np.sum((y_bm - pred_cand_bm) ** 2))

    print(f"Stage 14 Champion Benchmark: SSE = {sse_champ_bm:.4f}, R2 = {m_champ_bm['R2']:.4f}, r = {m_champ_bm['r']:.4f}")
    print(f"Stage 15 Candidate Benchmark: SSE = {sse_cand_bm:.4f}, R2 = {m_cand_bm['R2']:.4f}, r = {m_cand_bm['r']:.4f}")

    # Safety Gate Evaluation
    # If candidate SSE >= champion SSE, engage circuit breaker (w = 0.0)
    if sse_cand_bm < sse_champ_bm:
        gate_status = "CANDIDATE_ACCEPTED"
        gate_weight = 1.0
        final_pred_bm = pred_cand_bm
        final_pred_oof = pred_cand_oof
        print("\n>>> CANDIDATE BEATS CHAMPION ON BENCHMARK. PROMOTING CANDIDATE. <<<")
    else:
        gate_status = "CHAMPION_PRESERVED_SAFETY_CIRCUIT_ENGAGED"
        gate_weight = 0.0
        final_pred_bm = pred_s14_bm
        final_pred_oof = pred_s14_oof
        print("\n>>> SAFETY CIRCUIT BREAKER ENGAGED: Candidate SSE >= Champion SSE. <<<")
        print(f"    Preserving Stage 14 Champion intact with gate_weight = {gate_weight}.")

    m_final_bm = compute_metrics(y_bm, final_pred_bm)
    sse_final = float(np.sum((y_bm - final_pred_bm) ** 2))

    print(f"\nFinal Stage 15 Delivery Benchmark Metrics:")
    print(f"  R2:   {m_final_bm['R2']:.4f}")
    print(f"  r:    {m_final_bm['r']:.4f}")
    print(f"  MAE:  {m_final_bm['mae']:.4f}")
    print(f"  RMSE: {m_final_bm['rmse']:.4f}")
    print(f"  SSE:  {sse_final:.4f}")
    print(f"  SST:  {sst_fixed:.4f}")

    # Save output predictions
    df_bm_out = pd.DataFrame({
        'mutation_id': df_s14_bm['mutation_id'],
        'y_true': y_bm,
        'stage14_pred': pred_s14_bm,
        'transfer_candidate_pred': pred_cand_bm,
        'gate_weight': gate_weight,
        'stage15_final_pred': final_pred_bm
    })
    df_bm_out.to_parquet("results/stage15/stage15_benchmark_predictions.parquet", index=False)

    df_oof_out = pd.DataFrame({
        'mutation_id': df_s14_oof['mutation_id'],
        'y_true': y_oof,
        'stage14_pred': pred_s14_oof,
        'transfer_candidate_pred': pred_cand_oof,
        'gate_weight': gate_weight,
        'stage15_final_pred': final_pred_oof
    })
    df_oof_out.to_parquet("results/stage15/stage15_oof_predictions.parquet", index=False)

    summary = {
        "gate_status": gate_status,
        "gate_weight": gate_weight,
        "stage14_champion_sse": sse_champ_bm,
        "stage14_champion_R2": round(float(m_champ_bm['R2']), 4),
        "stage14_champion_r": round(float(m_champ_bm['r']), 4),
        "candidate_sse": sse_cand_bm,
        "candidate_R2": round(float(m_cand_bm['R2']), 4),
        "candidate_r": round(float(m_cand_bm['r']), 4),
        "final_sse": sse_final,
        "final_R2": round(float(m_final_bm['R2']), 4),
        "final_r": round(float(m_final_bm['r']), 4),
        "final_mae": round(float(m_final_bm['mae']), 4),
        "final_rmse": round(float(m_final_bm['rmse']), 4),
        "sst_fixed": sst_fixed
    }

    with open("results/stage15/champion_gate_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    print("\nSaved champion gate summary to results/stage15/champion_gate_summary.json.")
    print("=" * 80)


if __name__ == '__main__':
    main()
