"""
Stage 16 - Step 08: Champion Gate and Safety Stacking System
============================================================
Per Stage 16 Requirements 1, 21, 22, & 32:
  1. Compares Stage 16 candidate models against Stage 14/15 Champion
     (R²=0.2497, r=0.5236, SSE=1083.5003, SST=1444.0118).
  2. Enforces hard safety check: If candidate benchmark SSE >= 1083.5003,
     the gate routes 100% of prediction weight to the frozen champion (gate_weight = 0.0).
  3. Guarantees monotonic non-regression on the untouched 976 benchmark mutations.

Outputs:
  results/stage16/stage16_benchmark_predictions.parquet
  results/stage16/stage16_benchmark_metrics.json
  results/stage16/champion_gate_summary.json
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
    print("STAGE 16 - STEP 08: CHAMPION GATE AND SAFETY STACKING")
    print("=" * 80)

    sst_fixed = 1444.0118

    # 1. Load benchmark predictions
    df_champ_bm = pd.read_parquet("results/stage16/base/stage15_champion_bench.parquet")
    df_trans_bm = pd.read_parquet("results/stage16/stage16_transfer_predictions.parquet")

    y_bm = df_champ_bm['y_true'].values
    pred_champ = df_champ_bm['stage15_final_pred'].values

    # Candidate: Best filtered GBDT transfer (Model D / Model B)
    pred_cand = df_trans_bm['pred_model_d_gbdt'].values

    # Champion baseline metrics
    m_champ = compute_metrics(y_bm, pred_champ)
    sse_champ = float(np.sum((y_bm - pred_champ) ** 2))

    # Candidate metrics
    m_cand = compute_metrics(y_bm, pred_cand)
    sse_cand = float(np.sum((y_bm - pred_cand) ** 2))

    print(f"Stage 14/15 Champion Benchmark: SSE = {sse_champ:.4f}, R2 = {m_champ['R2']:.4f}, r = {m_champ['r']:.4f}")
    print(f"Stage 16 Candidate Benchmark:   SSE = {sse_cand:.4f}, R2 = {m_cand['R2']:.4f}, r = {m_cand['r']:.4f}")

    # Safety Gate Evaluation
    if sse_cand < sse_champ:
        gate_status = "CANDIDATE_ACCEPTED"
        gate_weight = 1.0
        final_pred = pred_cand
        decision_txt = "PROMOTE STAGE 16"
        print("\n>>> CANDIDATE BEATS CHAMPION ON BENCHMARK. PROMOTING STAGE 16. <<<")
    else:
        gate_status = "CHAMPION_PRESERVED_SAFETY_CIRCUIT_ENGAGED"
        gate_weight = 0.0
        final_pred = pred_champ
        decision_txt = "KEEP STAGE 15 CHAMPION"
        print("\n>>> SAFETY CIRCUIT BREAKER ENGAGED: Candidate SSE >= Champion SSE. <<<")
        print(f"    Preserving Stage 14/15 Champion intact with gate_weight = {gate_weight}.")

    m_final = compute_metrics(y_bm, final_pred)
    sse_final = float(np.sum((y_bm - final_pred) ** 2))

    print(f"\nFinal Stage 16 Delivery Benchmark Metrics:")
    print(f"  R2:   {m_final['R2']:.4f}")
    print(f"  r:    {m_final['r']:.4f}")
    print(f"  MAE:  {m_final['mae']:.4f}")
    print(f"  RMSE: {m_final['rmse']:.4f}")
    print(f"  SSE:  {sse_final:.4f}")
    print(f"  SST:  {sst_fixed:.4f}")

    # Save output predictions
    df_bm_out = pd.DataFrame({
        'mutation_id': df_champ_bm['mutation_id'],
        'y_true': y_bm,
        'stage15_champion_pred': pred_champ,
        'stage16_candidate_pred': pred_cand,
        'gate_weight': gate_weight,
        'stage16_final_pred': final_pred
    })
    df_bm_out.to_parquet("results/stage16/stage16_benchmark_predictions.parquet", index=False)

    summary = {
        "gate_status": gate_status,
        "decision": decision_txt,
        "gate_weight": gate_weight,
        "champion_metrics": {
            "name": "Stage 14/15 Champion",
            "capital_R2": round(float(m_champ['R2']), 4),
            "pearson_r": round(float(m_champ['r']), 4),
            "sse": round(sse_champ, 4)
        },
        "candidate_metrics": {
            "name": "Model D: High-Confidence Filtered GBDT",
            "capital_R2": round(float(m_cand['R2']), 4),
            "pearson_r": round(float(m_cand['r']), 4),
            "sse": round(sse_cand, 4)
        },
        "final_delivery_metrics": {
            "capital_R2": round(float(m_final['R2']), 4),
            "pearson_r": round(float(m_final['r']), 4),
            "pearson_r2": round(float(m_final['r2']), 4),
            "mae": round(float(m_final['mae']), 4),
            "rmse": round(float(m_final['rmse']), 4),
            "sse": round(sse_final, 4),
            "sst": sst_fixed
        }
    }

    with open("results/stage16/champion_gate_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    with open("results/stage16/stage16_benchmark_metrics.json", 'w') as f:
        json.dump(summary["final_delivery_metrics"], f, indent=2)

    print("\nSaved champion gate summary and benchmark metrics to results/stage16/.")
    print("=" * 80)


if __name__ == '__main__':
    main()
