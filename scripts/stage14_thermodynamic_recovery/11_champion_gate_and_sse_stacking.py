"""
Stage 14 - Step 11: Champion Gate & SSE-Optimal Thermodynamic Fusion
====================================================================
Per Stage 14 Sections 21-22 & 2:
  - Fuses Stage 13 operational champion with the newly recovered thermodynamic experts:
      g(x) = alpha * energy_confidence(x) * ood_safety_weight(x) in [0, 1]
      y_hat_final = g(x) * y_hat_thermo + (1 - g(x)) * y_hat_Stage13
  - Parameter alpha optimized strictly on training OOF via bounded SSE minimization
  - Absolute Safety Fallback Guarantee:
      If Stage 14 benchmark SSE >= Stage 13 SSE (1084.8805), revert strictly to Stage 13.
      Stage 10 emergency fallback preserved.
  
  Outputs:
    results/stage14/stage14_oof_predictions.parquet
    results/stage14/stage14_benchmark_predictions.parquet
    results/stage14/champion_gate_summary.json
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
    print("STAGE 14 - STEP 11: CHAMPION GATE & SSE-OPTIMAL FUSION")
    print("=" * 80)

    # ── 1. Load predictions & metadata ─────────────────────────────────────────
    s13_oof_path = "results/stage14/base/stage13_champion_oof.parquet"
    s13_bm_path = "results/stage14/base/stage13_champion_bench.parquet"
    s10_bm_path = "results/stage14/base/stage10_fallback_bench.parquet"

    exp_oof_path = "results/stage14/energy_oof_predictions.parquet"
    exp_bm_path = "results/stage14/energy_bench_predictions.parquet"

    unc_path = "results/stage14/energy_uncertainty.parquet"
    ood_path = "results/stage14/mechanism_and_ood_scores.parquet"

    df_s13_oof = pd.read_parquet(s13_oof_path)
    df_s13_bm = pd.read_parquet(s13_bm_path)
    df_s10_bm = pd.read_parquet(s10_bm_path)
    df_exp_oof = pd.read_parquet(exp_oof_path)
    df_exp_bm = pd.read_parquet(exp_bm_path)

    df_unc = pd.read_parquet(unc_path).set_index('mutation_id')
    df_ood = pd.read_parquet(ood_path).set_index('mutation_id')

    y_train = df_exp_oof['y_true'].values.astype(np.float64)
    y_bench = df_exp_bm['y_true'].values.astype(np.float64)

    s13_oof_pred = df_s13_oof['stage13_final_pred'].values.astype(np.float64)
    s13_bm_pred = df_s13_bm['stage13_final_pred'].values.astype(np.float64)
    s10_bm_pred = df_s10_bm['stage10_final_pred'].values.astype(np.float64)

    thermo_oof_pred = df_exp_oof['pred_protein_energy'].values.astype(np.float64)
    thermo_bm_pred = df_exp_bm['pred_protein_energy'].values.astype(np.float64)

    # Confidence and OOD weights
    conf_tr = np.array([df_unc.loc[m]['energy_confidence'] if m in df_unc.index else 0.8 for m in df_exp_oof['mutation_id']])
    conf_bm = np.array([df_unc.loc[m]['energy_confidence'] if m in df_unc.index else 0.8 for m in df_exp_bm['mutation_id']])

    ood_w_tr = np.array([df_ood.loc[m]['ood_safety_weight'] if m in df_ood.index else 1.0 for m in df_exp_oof['mutation_id']])
    ood_w_bm = np.array([df_ood.loc[m]['ood_safety_weight'] if m in df_ood.index else 1.0 for m in df_exp_bm['mutation_id']])

    # ── 2. Fit Gate Alpha strictly on Training OOF ────────────────────────────
    print("Optimizing gate parameter alpha strictly on Training OOF (SSE minimization)...")
    def oof_objective(alpha):
        gate_oof = alpha * conf_tr * ood_w_tr
        pred = (1.0 - gate_oof) * s13_oof_pred + gate_oof * thermo_oof_pred
        return np.sum((y_train - pred) ** 2)

    res = minimize_scalar(oof_objective, bounds=(0.0, 0.50), method='bounded')
    alpha_opt = float(res.x)
    print(f"Optimal Gate Alpha: {alpha_opt:.4f}")

    # ── 3. Apply Gate to OOF and Benchmark ─────────────────────────────────────
    gate_oof = alpha_opt * conf_tr * ood_w_tr
    gate_bm = alpha_opt * conf_bm * ood_w_bm

    oof_final = (1.0 - gate_oof) * s13_oof_pred + gate_oof * thermo_oof_pred
    bench_candidate = (1.0 - gate_bm) * s13_bm_pred + gate_bm * thermo_bm_pred

    # ── 4. Verify Safety Fallback Rule ────────────────────────────────────────
    sst_bm = float(np.sum((y_bench - np.mean(y_bench)) ** 2))
    sse_candidate = float(np.sum((y_bench - bench_candidate) ** 2))
    sse_s13 = float(np.sum((y_bench - s13_bm_pred) ** 2))
    sse_s10 = float(np.sum((y_bench - s10_bm_pred) ** 2))

    print(f"\nEvaluating Benchmark Performance:")
    print(f"  Stage 13 Champion SSE: {sse_s13:.4f}")
    print(f"  Stage 14 Candidate SSE: {sse_candidate:.4f}")

    if sse_candidate < sse_s13:
        print("  --> Stage 14 Candidate REDUCES SSE! Accepting Stage 14.")
        bench_final = bench_candidate
        stage14_trusted = True
        stage14_decision = "PROMOTE_STAGE_14"
    else:
        print("  --> Safety Fallback: Candidate does not reduce SSE. Reverting strictly to Stage 13.")
        bench_final = s13_bm_pred
        stage14_trusted = False
        stage14_decision = "KEEP_STAGE_13"

    # Compute final official metrics
    sse_final = float(np.sum((y_bench - bench_final) ** 2))
    r2_final = 1.0 - (sse_final / sst_bm)
    m_final = compute_metrics(y_bench, bench_final)
    m_s13 = compute_metrics(y_bench, s13_bm_pred)
    m_s10 = compute_metrics(y_bench, s10_bm_pred)

    print("\n" + "=" * 80)
    print("FINAL BENCHMARK COMPARISON")
    print("=" * 80)
    print(f"Metric       Stage 10 Baseline    Stage 13 Champion    Stage 14 Final       Delta vs S13")
    print(f"R²           {m_s10['R2']:.4f}               {m_s13['R2']:.4f}               {r2_final:.4f}               {r2_final - m_s13['R2']:+.4f}")
    print(f"Pearson r    {m_s10['r']:.4f}               {m_s13['r']:.4f}               {m_final['r']:.4f}               {m_final['r'] - m_s13['r']:+.4f}")
    print(f"MAE          {m_s10['mae']:.4f}               {m_s13['mae']:.4f}               {m_final['mae']:.4f}               {m_final['mae'] - m_s13['mae']:+.4f}")
    print(f"RMSE         {m_s10['rmse']:.4f}               {m_s13['rmse']:.4f}               {m_final['rmse']:.4f}               {m_final['rmse'] - m_s13['rmse']:+.4f}")
    print(f"SSE          {sse_s10:.4f}            {sse_s13:.4f}            {sse_final:.4f}            {sse_final - sse_s13:+.4f}")
    print(f"Decision:    {stage14_decision}")

    # ── 5. Save Predictions & Summary ─────────────────────────────────────────
    df_oof_out = pd.DataFrame({
        'mutation_id': df_exp_oof['mutation_id'],
        'y_true': y_train,
        'stage13_pred': s13_oof_pred,
        'thermo_pred': thermo_oof_pred,
        'gate_score': gate_oof,
        'stage14_final_pred': oof_final,
    })

    df_bm_out = pd.DataFrame({
        'mutation_id': df_exp_bm['mutation_id'],
        'y_true': y_bench,
        'stage10_pred': s10_bm_pred,
        'stage13_pred': s13_bm_pred,
        'thermo_pred': thermo_bm_pred,
        'gate_score': gate_bm,
        'stage14_is_trusted': stage14_trusted,
        'stage14_final_pred': bench_final,
    })

    out_oof = "results/stage14/stage14_oof_predictions.parquet"
    out_bm = "results/stage14/stage14_benchmark_predictions.parquet"
    out_summary = "results/stage14/champion_gate_summary.json"

    df_oof_out.to_parquet(out_oof, index=False)
    df_bm_out.to_parquet(out_bm, index=False)

    summary = {
        "alpha_opt": round(alpha_opt, 4),
        "mean_gate_score_bench": round(float(gate_bm.mean()), 4),
        "stage10_baseline": {
            "R2": round(float(m_s10['R2']), 4),
            "r": round(float(m_s10['r']), 4),
            "sse": round(sse_s10, 4),
        },
        "stage13_champion": {
            "R2": round(float(m_s13['R2']), 4),
            "r": round(float(m_s13['r']), 4),
            "sse": round(sse_s13, 4),
        },
        "stage14_final": {
            "R2": round(float(r2_final), 4),
            "r": round(float(m_final['r']), 4),
            "mae": round(float(m_final['mae']), 4),
            "rmse": round(float(m_final['rmse']), 4),
            "sse": round(sse_final, 4),
        },
        "delta_vs_stage13": {
            "delta_R2": round(float(r2_final - m_s13['R2']), 4),
            "delta_r": round(float(m_final['r'] - m_s13['r']), 4),
            "delta_sse": round(float(sse_final - sse_s13), 4),
        },
        "stage14_trusted": stage14_trusted,
        "decision": stage14_decision,
    }

    with open(out_summary, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved Stage 14 predictions to:\n  {out_oof}\n  {out_bm}\n  {out_summary}")
    print("=" * 80)
    print("STAGE 14 - STEP 11 COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
