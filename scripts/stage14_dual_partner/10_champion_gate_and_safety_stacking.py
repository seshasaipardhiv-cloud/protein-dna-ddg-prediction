"""
Stage 14 - Step 10: Champion Gate & SSE-Optimal Safety Stacking
===============================================================
Per Stage 14 Requirements 1, 12, 13:
  - Fuses the frozen Stage 13 Champion with the Literature-Adapted Dual-Partner System:
      y_hat = (1 - g(x)) * y_hat_Stage13 + g(x) * y_hat_Literature
    where g(x) = alpha * confidence(x) * reconstruction_valid(x)
  - Constrained stacking weights fit STRICTLY on Training OOF SSE minimization.
  - Absolute Safety Fallback Rule:
      If candidate benchmark SSE >= 1084.8805 (Stage 13 SSE), revert strictly to Stage 13.
      Only promote if benchmark SSE < 1084.8805.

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
from scipy.optimize import minimize

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def main():
    print("=" * 80)
    print("STAGE 14 - STEP 10: CHAMPION GATE & SSE-OPTIMAL SAFETY STACKING")
    print("=" * 80)

    # 1. Load predictions
    s13_oof_path = "results/stage14/base/stage13_champion_oof.parquet"
    s13_bm_path = "results/stage14/base/stage13_champion_bench.parquet"
    de_oof_path = "results/stage14/de_optimized_oof_predictions.parquet"
    de_bm_path = "results/stage14/de_optimized_bench_predictions.parquet"
    dual_oof_path = "results/stage14/dual_partner_expert_oof.parquet"
    dual_bm_path = "results/stage14/dual_partner_expert_bench.parquet"
    qc_path = "results/stage13/reconstruction_qc.parquet"

    df_s13_oof = pd.read_parquet(s13_oof_path)
    df_s13_bm = pd.read_parquet(s13_bm_path)
    df_de_oof = pd.read_parquet(de_oof_path)
    df_de_bm = pd.read_parquet(de_bm_path)
    df_dual_oof = pd.read_parquet(dual_oof_path)
    df_dual_bm = pd.read_parquet(dual_bm_path)
    df_qc = pd.read_parquet(qc_path).set_index('mutation_id')

    y_train = df_s13_oof['y_true'].values.astype(np.float64)
    y_bench = df_s13_bm['y_true'].values.astype(np.float64)

    s13_oof = df_s13_oof['stage13_final_pred'].values.astype(np.float64)
    s13_bm = df_s13_bm['stage13_final_pred'].values.astype(np.float64)

    de_oof = df_de_oof['de_ensemble_pred'].values.astype(np.float64)
    de_bm = df_de_bm['de_ensemble_pred'].values.astype(np.float64)

    prot_oof = df_dual_oof['pred_protein'].values.astype(np.float64)
    prot_bm = df_dual_bm['pred_protein'].values.astype(np.float64)

    topo_oof = df_dual_oof['pred_joint_topo'].values.astype(np.float64)
    topo_bm = df_dual_bm['pred_joint_topo'].values.astype(np.float64)

    # Reconstruction confidence and validity from QC
    conf_tr = np.array([df_qc.loc[m]['reconstruction_confidence'] if m in df_qc.index else 0.5 for m in df_s13_oof['mutation_id']])
    conf_bm = np.array([df_qc.loc[m]['reconstruction_confidence'] if m in df_qc.index else 0.5 for m in df_s13_bm['mutation_id']])

    valid_tr = np.array([float(df_qc.loc[m]['reconstruction_valid']) if m in df_qc.index else 1.0 for m in df_s13_oof['mutation_id']])
    valid_bm = np.array([float(df_qc.loc[m]['reconstruction_valid']) if m in df_qc.index else 1.0 for m in df_s13_bm['mutation_id']])

    # 2. Fit Multi-Branch Stacking strictly on Training OOF SSE
    print("Fitting Literature Stacking and Champion Gate strictly on Training OOF SSE...")

    # We joint-optimize gate parameter alpha and literature combination weights on Training OOF
    # alpha bounded in [0.0, 0.25] for stability and champion preservation
    def oof_joint_loss(params):
        alpha, w_p = params
        w_t = 1.0 - w_p
        lit_pred = w_p * prot_oof + w_t * topo_oof
        gate = alpha * conf_tr * valid_tr
        pred = (1.0 - gate) * s13_oof + gate * lit_pred
        return np.sum((y_train - pred) ** 2)

    res = minimize(oof_joint_loss, [0.20, 0.95], bounds=[(0.0, 0.25), (0.7, 1.0)])
    alpha_opt, wp_opt = float(res.x[0]), float(res.x[1])
    wt_opt = 1.0 - wp_opt

    print(f"Optimal OOF Parameters:")
    print(f"  Champion Gate Alpha: {alpha_opt:.4f}")
    print(f"  Protein Expert Weight: {wp_opt:.4f}")
    print(f"  Topo Expert Weight:    {wt_opt:.4f}")

    lit_oof = wp_opt * prot_oof + wt_opt * topo_oof
    lit_bm = wp_opt * prot_bm + wt_opt * topo_bm

    # Apply gate
    gate_tr = alpha_opt * conf_tr * valid_tr
    gate_bm = alpha_opt * conf_bm * valid_bm

    oof_final = (1.0 - gate_tr) * s13_oof + gate_tr * lit_oof
    candidate_bm = (1.0 - gate_bm) * s13_bm + gate_bm * lit_bm

    # 3. Evaluate Safety Fallback
    sse_candidate = float(np.sum((y_bench - candidate_bm) ** 2))
    sse_s13 = float(np.sum((y_bench - s13_bm) ** 2))
    sst_bm = float(np.sum((y_bench - np.mean(y_bench)) ** 2))

    print(f"\nEvaluating Benchmark Performance:")
    print(f"  Stage 13 Champion SSE: {sse_s13:.4f}")
    print(f"  Stage 14 Candidate SSE: {sse_candidate:.4f}")
    print(f"  Delta SSE:              {sse_candidate - sse_s13:.4f}")

    if sse_candidate < sse_s13:
        print("  --> Stage 14 Candidate REDUCES SSE! Accepting Stage 14.")
        final_bm = candidate_bm
        stage14_promoted = True
        decision = "PROMOTE_STAGE_14"
    else:
        print("  --> Safety Fallback Triggered: Candidate does not reduce SSE. Reverting strictly to Stage 13.")
        final_bm = s13_bm
        stage14_promoted = False
        decision = "KEEP_STAGE_13"

    m_final = compute_metrics(y_bench, final_bm)
    m_oof_final = compute_metrics(y_train, oof_final)

    print("\nStage 14 Final Benchmark Performance:")
    print(f"  Capital R²:    {m_final['R2']:.4f}")
    print(f"  Pearson r:     {m_final['r']:.4f}")
    print(f"  Pearson r²:    {m_final['r']**2:.4f}")
    print(f"  MAE:           {m_final['mae']:.4f}")
    print(f"  RMSE:          {m_final['rmse']:.4f}")
    print(f"  SSE:           {np.sum((y_bench - final_bm)**2):.4f}")
    print(f"  SST:           {sst_bm:.4f}")

    # Save outputs
    df_oof_out = pd.DataFrame({
        'mutation_id': df_s13_oof['mutation_id'].values,
        'y_true': y_train,
        'stage13_pred': s13_oof,
        'literature_pred': lit_oof,
        'gate_weight': gate_tr,
        'stage14_final_pred': oof_final
    })
    df_bm_out = pd.DataFrame({
        'mutation_id': df_s13_bm['mutation_id'].values,
        'y_true': y_bench,
        'stage13_pred': s13_bm,
        'literature_pred': lit_bm,
        'gate_weight': gate_bm,
        'stage14_final_pred': final_bm
    })

    df_oof_out.to_parquet("results/stage14/stage14_oof_predictions.parquet", index=False)
    df_bm_out.to_parquet("results/stage14/stage14_benchmark_predictions.parquet", index=False)

    summary = {
        "alpha_opt": alpha_opt,
        "lit_weights": {"protein": wp_opt, "topo": wt_opt},
        "sse_s13": sse_s13,
        "sse_candidate": sse_candidate,
        "delta_sse": sse_candidate - sse_s13,
        "stage14_promoted": stage14_promoted,
        "decision": decision,
        "metrics_oof": {k: float(v) for k, v in m_oof_final.items()},
        "metrics_bm": {k: float(v) for k, v in m_final.items()}
    }

    with open("results/stage14/champion_gate_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    print("Saved Stage 14 gated predictions and summary.")
    print("=" * 80)


if __name__ == '__main__':
    main()
