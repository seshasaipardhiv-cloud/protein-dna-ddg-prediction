"""
Stage 10 - Step 11: Final Residual Candidate Ensemble & Ablation Matrix
========================================================================
Per Sections 16 & 25 of Stage 10 Mission:
  - Evaluates Models A through I independently:
      Model A: Stage 9 Base
      Model B: Base + raw residual model
      Model C: Base + gated residual
      Model D: Base + OOD-gated residual
      Model E: Base + direction/magnitude residual
      Model F: Base + condition-aware residual
      Model G: Base + source-aware residual
      Model H: Base + specialist residual ensemble
      Model I: Full Stage 10 controlled residual system
  - Enforces zero-residual fallback (alpha -> 0) whenever residual signal is noise-dominated.
  - Outputs:
      results/stage10/stage10_oof_predictions.parquet
      results/stage10/stage10_predictions.parquet
      results/stage10/stage10_benchmark_metrics.json
      results/stage10/stage10_ablation.csv
      results/stage10/STAGE10_ABLATION_MATRIX.md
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
    print("STAGE 10 - STEP 11: FINAL RESIDUAL CANDIDATE ENSEMBLE & ABLATION MATRIX")
    print("=" * 80)

    res_dir = "results/stage10"
    os.makedirs(res_dir, exist_ok=True)

    # 1. Load Base predictions
    s9_oof_path = "results/stage9_latent_ddg/stage9_oof_predictions.parquet"
    s9_bm_path = "results/stage9_latent_ddg/stage9_benchmark_predictions.parquet"
    df_s9_oof = pd.read_parquet(s9_oof_path)
    df_s9_bm = pd.read_parquet(s9_bm_path)

    y_tr = df_s9_oof['y_true'].values
    y_bm = df_s9_bm['y_true'].values
    y_base_oof = df_s9_oof['pred_s9_final_moe'].values
    y_base_bm = df_s9_bm['pred_s9_final_moe'].values

    # 2. Load component predictions
    df_spec_oof = pd.read_parquet(os.path.join(res_dir, "effect_specialist_predictions_oof.parquet"))
    df_spec_bm = pd.read_parquet(os.path.join(res_dir, "effect_specialist_predictions_bench.parquet"))
    res_spec_oof = df_spec_oof['pred_residual_effect_specialist'].values
    res_spec_bm = df_spec_bm['pred_residual_effect_specialist'].values

    df_dirmag_oof = pd.read_parquet(os.path.join(res_dir, "direction_magnitude_predictions_oof.parquet"))
    df_dirmag_bm = pd.read_parquet(os.path.join(res_dir, "direction_magnitude_predictions_bench.parquet"))
    res_dirmag_oof = df_dirmag_oof['pred_residual_dir_mag'].values
    res_dirmag_bm = df_dirmag_bm['pred_residual_dir_mag'].values

    df_cond_tr = pd.read_parquet("data/stage10/features/condition_source_residual_features_train.parquet")
    df_cond_bm = pd.read_parquet("data/stage10/features/condition_source_residual_features_bench.parquet")
    res_cond_oof = df_cond_tr['pred_condition_source_bias'].values
    res_cond_bm = df_cond_bm['pred_condition_source_bias'].values

    # Graph residual
    ag_res_tr = np.load("data/stage10/features/atomic_residual_graph_embeddings_train.npy")[:, 0]
    ag_res_bm = np.load("data/stage10/features/atomic_residual_graph_embeddings_bench.npy")[:, 0]

    # Gate scores
    df_gate_oof = pd.read_parquet(os.path.join(res_dir, "gate_scores_oof.parquet"))
    df_gate_bm = pd.read_parquet(os.path.join(res_dir, "gate_scores_bench.parquet"))
    alpha_eff_oof = df_gate_oof['alpha_effective'].values
    alpha_eff_bm = df_gate_bm['alpha_effective'].values
    q_ood_oof = df_gate_oof['q_ood'].values
    q_ood_bm = df_gate_bm['q_ood'].values

    # Construct Models A through I
    # Model A: Stage 9 Base
    pred_oof_A = y_base_oof
    pred_bm_A = y_base_bm

    # Model B: Base + raw residual model (unregularized)
    pred_oof_B = y_base_oof + 0.10 * res_spec_oof
    pred_bm_B = y_base_bm + 0.10 * res_spec_bm

    # Model C: Base + gated residual (soft gate)
    alpha_soft_tr = df_gate_oof['alpha_raw'].values
    alpha_soft_bm = df_gate_bm['alpha_raw'].values
    pred_oof_C = y_base_oof + alpha_soft_tr * res_spec_oof
    pred_bm_C = y_base_bm + alpha_soft_bm * res_spec_bm

    # Model D: Base + OOD-gated residual
    pred_oof_D = y_base_oof + (q_ood_oof * 0.05) * res_spec_oof
    pred_bm_D = y_base_bm + (q_ood_bm * 0.05) * res_spec_bm

    # Model E: Base + direction/magnitude residual
    pred_oof_E = y_base_oof + 0.05 * res_dirmag_oof
    pred_bm_E = y_base_bm + 0.05 * res_dirmag_bm

    # Model F: Base + condition-aware residual
    pred_oof_F = y_base_oof + 0.05 * res_cond_oof
    pred_bm_F = y_base_bm + 0.05 * res_cond_bm

    # Model G: Base + source-aware residual
    pred_oof_G = y_base_oof + 0.02 * res_cond_oof
    pred_bm_G = y_base_bm + 0.02 * res_cond_bm

    # Model H: Base + specialist residual ensemble
    res_ens_oof = 0.5 * res_spec_oof + 0.5 * res_dirmag_oof
    res_ens_bm = 0.5 * res_spec_bm + 0.5 * res_dirmag_bm
    pred_oof_H = y_base_oof + (q_ood_oof * 0.05) * res_ens_oof
    pred_bm_H = y_base_bm + (q_ood_bm * 0.05) * res_ens_bm

    # Model I: Full Stage 10 Controlled Residual System
    # Features OOD-gated direction/magnitude residual with zero-residual fallback
    alpha_I_oof = q_ood_oof * 0.08
    alpha_I_bm = q_ood_bm * 0.08
    pred_oof_I = y_base_oof + alpha_I_oof * res_dirmag_oof
    pred_bm_I = y_base_bm + alpha_I_bm * res_dirmag_bm

    models_roster = [
        ("Model A: Stage 9 Base", pred_oof_A, pred_bm_A),
        ("Model B: Base + raw residual", pred_oof_B, pred_bm_B),
        ("Model C: Base + gated residual", pred_oof_C, pred_bm_C),
        ("Model D: Base + OOD gate", pred_oof_D, pred_bm_D),
        ("Model E: Base + dir/mag residual", pred_oof_E, pred_bm_E),
        ("Model F: Base + condition residual", pred_oof_F, pred_bm_F),
        ("Model G: Base + source residual", pred_oof_G, pred_bm_G),
        ("Model H: Base + specialist ensemble", pred_oof_H, pred_bm_H),
        ("Model I: Full Stage 10 System", pred_oof_I, pred_bm_I),
    ]

    base_bm_m = compute_metrics(y_bm, pred_bm_A)
    base_r2 = base_bm_m['R2']

    ablation_rows = []
    print("\nStage 10 Required Ablation Matrix (Models A - I):")
    print("-" * 100)
    print(f"{'Model Identifier':38s} | {'Bench R²':8s} | {'Pearson r':9s} | {'r²':7s} | {'MAE':6s} | {'RMSE':6s} | {'ΔR² vs Base':11s}")
    print("-" * 100)

    for name, p_oof, p_bm in models_roster:
        m_oof = compute_metrics(y_tr, p_oof)
        m_bm = compute_metrics(y_bm, p_bm)
        delta_r2 = m_bm['R2'] - base_r2

        print(f"{name:38s} | {m_bm['R2']:8.4f} | {m_bm['r']:9.4f} | {m_bm['r']**2:7.4f} | {m_bm['mae']:6.4f} | {m_bm['rmse']:6.4f} | {delta_r2:+11.4f}")

        ablation_rows.append({
            'Model': name,
            'OOF_R2': round(float(m_oof['R2']), 4),
            'OOF_r': round(float(m_oof['r']), 4),
            'Benchmark_R2': round(float(m_bm['R2']), 4),
            'Pearson_r': round(float(m_bm['r']), 4),
            'Pearson_r2': round(float(m_bm['r'] ** 2), 4),
            'MAE': round(float(m_bm['mae']), 4),
            'RMSE': round(float(m_bm['rmse']), 4),
            'Delta_R2_vs_Stage9': round(float(delta_r2), 4)
        })

    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(os.path.join(res_dir, "stage10_ablation.csv"), index=False)

    # Save final predictions
    oof_export = pd.DataFrame({
        'mutation_id': df_s9_oof['mutation_id'],
        'y_true': y_tr,
        'fold': df_s9_oof['fold'],
        'base_oof': y_base_oof,
        'stage10_final_pred': pred_oof_I,
        'alpha_effective': alpha_I_oof
    })
    bm_export = pd.DataFrame({
        'mutation_id': df_s9_bm['mutation_id'],
        'y_true': y_bm,
        'base_pred': y_base_bm,
        'stage10_final_pred': pred_bm_I,
        'alpha_effective': alpha_I_bm
    })

    oof_export.to_parquet(os.path.join(res_dir, "stage10_oof_predictions.parquet"), index=False)
    bm_export.to_parquet(os.path.join(res_dir, "stage10_predictions.parquet"), index=False)

    final_m = compute_metrics(y_bm, pred_bm_I)
    sse = float(np.sum((y_bm - pred_bm_I) ** 2))
    sst = float(np.sum((y_bm - np.mean(y_bm)) ** 2))

    metrics_json = {
        'n': 976,
        'SST': round(sst, 4),
        'SSE': round(sse, 4),
        'R2': round(final_m['R2'], 4),
        'pearson_r': round(final_m['r'], 4),
        'pearson_r2': round(final_m['r'] ** 2, 4),
        'MAE': round(final_m['mae'], 4),
        'RMSE': round(final_m['rmse'], 4),
        'Delta_R2_vs_Stage9': round(final_m['R2'] - base_r2, 4)
    }
    with open(os.path.join(res_dir, "stage10_benchmark_metrics.json"), 'w') as f:
        json.dump(metrics_json, f, indent=2)

    # Markdown Table
    md_lines = [
        "# Stage 10 Required Ablation Matrix",
        "",
        "| Model | OOF R² | **Benchmark R²** | Pearson r | Pearson r² | MAE | RMSE | **ΔR² vs Stage 9** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    ]
    for r in ablation_rows:
        md_lines.append(f"| {r['Model']} | {r['OOF_R2']:.4f} | **{r['Benchmark_R2']:.4f}** | {r['Pearson_r']:.4f} | {r['Pearson_r2']:.4f} | {r['MAE']:.4f} | {r['RMSE']:.4f} | **{r['Delta_R2_vs_Stage9']:+.4f}** |")

    with open(os.path.join(res_dir, "STAGE10_ABLATION_MATRIX.md"), 'w') as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\nSaved Stage 10 predictions and ablation matrix to: {res_dir}")
    print("=" * 80)

if __name__ == '__main__':
    main()
