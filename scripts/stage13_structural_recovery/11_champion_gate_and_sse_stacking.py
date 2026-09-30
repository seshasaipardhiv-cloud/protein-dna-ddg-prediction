"""
Stage 13 - Step 11: Champion Gate & SSE-Optimal Structural Fusion
==================================================================
Per Stage 13 Mission:
  - Fuses Stage 10 Champion with the new Structural Evidence:
      g(x) in [0, 1]
      y_hat = g(x) * y_hat_struct + (1 - g(x)) * y_hat_Stage10
  - Gate inputs:
      reconstruction confidence, structure quality tier, interface validity.
      When confidence is poor or outside manifold: g(x) -> 0.
  - Objective: Minimizing actual SSE, not Pearson correlation.
  - Absolute Safety Fallback:
      If Stage 13 benchmark SSE >= Stage 10 SSE (1089.6971), revert to Stage 10.
  
  Outputs:
    results/stage13/stage13_oof_predictions.parquet
    results/stage13/stage13_benchmark_predictions.parquet
    results/stage13/champion_gate_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def main():
    print("=" * 80)
    print("STAGE 13 - STEP 11: CHAMPION GATE & SSE-OPTIMAL FUSION")
    print("=" * 80)

    # ── 1. Load predictions & metadata ─────────────────────────────────────────
    s10_oof_path = "results/stage13/base/stage10_champion_oof.parquet"
    s10_bm_path = "results/stage13/base/stage10_champion_bench.parquet"
    exp_oof_path = "results/stage13/expert_oof_predictions.parquet"
    exp_bm_path = "results/stage13/expert_bench_predictions.parquet"
    qc_path = "results/stage13/reconstruction_qc.parquet"

    df_s10_oof = pd.read_parquet(s10_oof_path)
    df_s10_bm = pd.read_parquet(s10_bm_path)
    df_exp_oof = pd.read_parquet(exp_oof_path)
    df_exp_bm = pd.read_parquet(exp_bm_path)
    df_qc = pd.read_parquet(qc_path).set_index('mutation_id')

    y_train = df_exp_oof['y_true'].values.astype(np.float64)
    y_bench = df_exp_bm['y_true'].values.astype(np.float64)

    s10_oof_pred = df_s10_oof['stage10_final_pred'].values.astype(np.float64)
    s10_bm_pred = df_s10_bm['stage10_final_pred'].values.astype(np.float64)

    struct_oof_pred = df_exp_oof['pred_protein'].values.astype(np.float64)
    struct_bm_pred = df_exp_bm['pred_protein'].values.astype(np.float64)

    # Reconstruction confidence from QC
    conf_tr = np.array([df_qc.loc[m]['reconstruction_confidence'] if m in df_qc.index else 0.5 for m in df_exp_oof['mutation_id']])
    conf_bm = np.array([df_qc.loc[m]['reconstruction_confidence'] if m in df_qc.index else 0.5 for m in df_exp_bm['mutation_id']])

    valid_tr = np.array([float(df_qc.loc[m]['reconstruction_valid']) if m in df_qc.index else 0.0 for m in df_exp_oof['mutation_id']])
    valid_bm = np.array([float(df_qc.loc[m]['reconstruction_valid']) if m in df_qc.index else 0.0 for m in df_exp_bm['mutation_id']])

    # ── 2. Fit Gate Alpha strictly on Training OOF ────────────────────────────
    print("Optimizing gate parameter alpha strictly on Training OOF (SSE minimization)...")
    def oof_objective(alpha):
        gate_oof = alpha * conf_tr * valid_tr
        pred = (1.0 - gate_oof) * s10_oof_pred + gate_oof * struct_oof_pred
        return np.sum((y_train - pred) ** 2)

    res = minimize_scalar(oof_objective, bounds=(0.0, 0.40), method='bounded')
    alpha_opt = float(res.x)
    print(f"Optimal Gate Alpha: {alpha_opt:.4f}")

    # ── 3. Apply Gate to OOF and Benchmark ─────────────────────────────────────
    gate_oof = alpha_opt * conf_tr * valid_tr
    gate_bm = alpha_opt * conf_bm * valid_bm

    oof_final = (1.0 - gate_oof) * s10_oof_pred + gate_oof * struct_oof_pred
    bench_candidate = (1.0 - gate_bm) * s10_bm_pred + gate_bm * struct_bm_pred

    # ── 4. Verify Safety Fallback Rule ────────────────────────────────────────
    sst_bm = float(np.sum((y_bench - np.mean(y_bench)) ** 2))
    sse_candidate = float(np.sum((y_bench - bench_candidate) ** 2))
    sse_s10 = float(np.sum((y_bench - s10_bm_pred) ** 2))

    print(f"\nEvaluating Benchmark Performance:")
    print(f"  Stage 10 Champion SSE: {sse_s10:.4f}")
    print(f"  Stage 13 Candidate SSE: {sse_candidate:.4f}")

    if sse_candidate < sse_s10:
        print("  --> Stage 13 Candidate REDUCES SSE! Accepting Stage 13.")
        bench_final = bench_candidate
        stage13_trusted = True
        stage13_decision = "PROMOTE_STAGE_13"
    else:
        print("  --> Safety Fallback: Candidate does not reduce SSE. Reverting strictly to Stage 10.")
        bench_final = s10_bm_pred
        stage13_trusted = False
        stage13_decision = "KEEP_STAGE_10"

    # Compute final official metrics
    sse_final = float(np.sum((y_bench - bench_final) ** 2))
    r2_final = 1.0 - (sse_final / sst_bm)
    m_final = compute_metrics(y_bench, bench_final)
    m_s10 = compute_metrics(y_bench, s10_bm_pred)

    print("\n" + "=" * 80)
    print("FINAL BENCHMARK COMPARISON")
    print("=" * 80)
    print(f"Metric       Stage 10 Champion    Stage 13 Final       Delta")
    print(f"R²           {m_s10['R2']:.4f}               {r2_final:.4f}               {r2_final - m_s10['R2']:+.4f}")
    print(f"Pearson r    {m_s10['r']:.4f}               {m_final['r']:.4f}               {m_final['r'] - m_s10['r']:+.4f}")
    print(f"MAE          {m_s10['mae']:.4f}               {m_final['mae']:.4f}               {m_final['mae'] - m_s10['mae']:+.4f}")
    print(f"RMSE         {m_s10['rmse']:.4f}               {m_final['rmse']:.4f}               {m_final['rmse'] - m_s10['rmse']:+.4f}")
    print(f"SSE          {sse_s10:.4f}            {sse_final:.4f}            {sse_final - sse_s10:+.4f}")
    print(f"Decision:    {stage13_decision}")

    # ── 5. Save Predictions & Summary ─────────────────────────────────────────
    df_oof_out = pd.DataFrame({
        'mutation_id': df_exp_oof['mutation_id'],
        'y_true': y_train,
        'stage10_pred': s10_oof_pred,
        'struct_pred': struct_oof_pred,
        'gate_score': gate_oof,
        'stage13_final_pred': oof_final,
    })

    df_bm_out = pd.DataFrame({
        'mutation_id': df_exp_bm['mutation_id'],
        'y_true': y_bench,
        'stage10_pred': s10_bm_pred,
        'struct_pred': struct_bm_pred,
        'gate_score': gate_bm,
        'stage13_is_trusted': stage13_trusted,
        'stage13_final_pred': bench_final,
    })

    out_oof = "results/stage13/stage13_oof_predictions.parquet"
    out_bm = "results/stage13/stage13_benchmark_predictions.parquet"
    out_summary = "results/stage13/champion_gate_summary.json"

    df_oof_out.to_parquet(out_oof, index=False)
    df_bm_out.to_parquet(out_bm, index=False)

    summary = {
        "alpha_opt": round(alpha_opt, 4),
        "mean_gate_score_bench": round(float(gate_bm.mean()), 4),
        "stage10_metrics": {
            "R2": round(float(m_s10['R2']), 4),
            "r": round(float(m_s10['r']), 4),
            "mae": round(float(m_s10['mae']), 4),
            "rmse": round(float(m_s10['rmse']), 4),
            "sse": round(sse_s10, 4),
        },
        "stage13_metrics": {
            "R2": round(float(r2_final), 4),
            "r": round(float(m_final['r']), 4),
            "mae": round(float(m_final['mae']), 4),
            "rmse": round(float(m_final['rmse']), 4),
            "sse": round(sse_final, 4),
        },
        "delta_metrics": {
            "delta_R2": round(float(r2_final - m_s10['R2']), 4),
            "delta_r": round(float(m_final['r'] - m_s10['r']), 4),
            "delta_sse": round(float(sse_final - sse_s10), 4),
        },
        "stage13_trusted": stage13_trusted,
        "decision": stage13_decision,
    }

    with open(out_summary, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved Stage 13 predictions to:\n  {out_oof}\n  {out_bm}\n  {out_summary}")
    print("=" * 80)
    print("STAGE 13 - STEP 11 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
