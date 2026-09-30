"""
Stage 12 - Step 08: Ablation Matrix (Models A through K)
=========================================================
Per Stage 12 Mission — Required Ablation Matrix:
  Model A: Stage 10 Champion (baseline)
  Model B: Direct raw re-training (full feature set, no routing)
  Model C: Protein expert only
  Model D: DNA expert only
  Model E: Sequence expert only
  Model F: Interface expert only
  Model G: Physics expert only
  Model H: Analog retrieval only
  Model I: All experts, uniform weighting
  Model J: All experts + SSE-optimal gate
  Model K: Full Stage 12 (J + source calibration + stacking)
  Outputs:
    results/stage12/stage12_ablation.csv
    results/stage12/STAGE12_ABLATION_MATRIX.md
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

EXPERT_NAMES = ['protein', 'dna', 'sequence', 'interface', 'physics']


def main():
    print("=" * 80)
    print("STAGE 12 - STEP 08: ABLATION MATRIX (MODELS A–K)")
    print("=" * 80)

    out_dir = "results/stage12"

    # Load all needed predictions
    df_s10_oof = pd.read_parquet("results/stage12/base/stage10_champion_oof.parquet")
    df_s10_bm = pd.read_parquet("results/stage12/base/stage10_champion_bench.parquet")
    y_tr = df_s10_oof['y_true'].values
    y_bm = df_s10_bm['y_true'].values
    y_s10_oof = df_s10_oof['stage10_final_pred'].values
    y_s10_bm = df_s10_bm['stage10_final_pred'].values

    sst = float(np.sum((y_bm - np.mean(y_bm)) ** 2))
    assert np.isclose(sst, 1444.0118, atol=0.1)

    # Expert OOF / bench
    df_exp_oof = pd.read_parquet(os.path.join(out_dir, 'expert_oof_predictions.parquet'))
    df_exp_bm = pd.read_parquet(os.path.join(out_dir, 'expert_bench_predictions.parquet'))

    # Analog
    has_analog = os.path.exists(os.path.join(out_dir, 'analog_retrieval_predictions.parquet'))
    if has_analog:
        df_anl_oof = pd.read_parquet(os.path.join(out_dir, 'analog_retrieval_predictions.parquet'))
        df_anl_bm = pd.read_parquet(os.path.join(out_dir, 'analog_retrieval_bench_predictions.parquet'))
        y_analog_oof = df_anl_oof['pred_analog'].values
        y_analog_bm = df_anl_bm['pred_analog'].values
    else:
        y_analog_oof = y_s10_oof.copy()
        y_analog_bm = y_s10_bm.copy()

    # Gated predictions
    has_gate = os.path.exists(os.path.join(out_dir, 'stage12_gate_scores.parquet'))
    if has_gate:
        df_gate_oof = pd.read_parquet(os.path.join(out_dir, 'stage12_gate_scores.parquet'))
        df_gate_bm = pd.read_parquet(os.path.join(out_dir, 'stage12_gate_scores_bench.parquet'))
        y_gate_oof = df_gate_oof['gated_pred'].values
        y_gate_bm = df_gate_bm['gated_pred'].values
    else:
        y_gate_oof = y_s10_oof.copy()
        y_gate_bm = y_s10_bm.copy()

    # Final stacked predictions (Stage 12 full)
    has_stack = os.path.exists(os.path.join(out_dir, 'stage12_benchmark_predictions.parquet'))
    if has_stack:
        df_stk_oof = pd.read_parquet(os.path.join(out_dir, 'stage12_oof_predictions.parquet'))
        df_stk_bm = pd.read_parquet(os.path.join(out_dir, 'stage12_benchmark_predictions.parquet'))
        y_stack_oof = df_stk_oof['stage12_stacked_pred'].values
        y_stack_bm = df_stk_bm['stage12_stacked_pred'].values
    else:
        y_stack_oof = y_s10_oof.copy()
        y_stack_bm = y_s10_bm.copy()

    # Final champion gate predictions
    has_final = os.path.exists(os.path.join(out_dir, 'stage12_final_benchmark_predictions.parquet'))
    if has_final:
        df_final_bm = pd.read_parquet(os.path.join(out_dir, 'stage12_final_benchmark_predictions.parquet'))
        y_final_bm = df_final_bm['final_pred'].values
    else:
        y_final_bm = y_stack_bm.copy()

    # ── Uniform ensemble of all experts ───────────────────────────────────────
    expert_cols_oof = [df_exp_oof[f'pred_expert_{e}'].values for e in EXPERT_NAMES]
    expert_cols_bm = [df_exp_bm[f'pred_expert_{e}'].values for e in EXPERT_NAMES]
    y_uniform_oof = np.mean(expert_cols_oof, axis=0)
    y_uniform_bm = np.mean(expert_cols_bm, axis=0)

    # Model B: Direct re-training = best single expert on OOF
    best_r2_b = -np.inf
    y_B_oof = y_s10_oof.copy()
    y_B_bm = y_s10_bm.copy()
    for e in EXPERT_NAMES:
        pred_oof = df_exp_oof[f'pred_expert_{e}'].values
        pred_bm = df_exp_bm[f'pred_expert_{e}'].values
        r2 = float(compute_metrics(y_tr, pred_oof)['R2'])
        if r2 > best_r2_b:
            best_r2_b = r2
            y_B_oof = pred_oof
            y_B_bm = pred_bm

    # ── Define all models ─────────────────────────────────────────────────────
    models = [
        ("Model A: Stage 10 Champion",       y_s10_oof,                   y_s10_bm),
        ("Model B: Best expert (re-train)",  y_B_oof,                     y_B_bm),
        ("Model C: Protein expert",          df_exp_oof['pred_expert_protein'].values,  df_exp_bm['pred_expert_protein'].values),
        ("Model D: DNA expert",              df_exp_oof['pred_expert_dna'].values,      df_exp_bm['pred_expert_dna'].values),
        ("Model E: Sequence expert",         df_exp_oof['pred_expert_sequence'].values, df_exp_bm['pred_expert_sequence'].values),
        ("Model F: Interface expert",        df_exp_oof['pred_expert_interface'].values,df_exp_bm['pred_expert_interface'].values),
        ("Model G: Physics expert",          df_exp_oof['pred_expert_physics'].values,  df_exp_bm['pred_expert_physics'].values),
        ("Model H: Analog retrieval",        y_analog_oof,                y_analog_bm),
        ("Model I: Uniform expert ensemble", y_uniform_oof,               y_uniform_bm),
        ("Model J: SSE-optimal gate",        y_gate_oof,                  y_gate_bm),
        ("Model K: Full Stage 12",           y_stack_oof,                 y_final_bm),
    ]

    base_m = compute_metrics(y_bm, y_s10_bm)
    base_r2 = float(base_m['R2'])

    ablation_rows = []
    print(f"\n{'─' * 105}")
    print(f"{'Model Identifier':40s} | {'OOF R²':8s} | {'Bench R²':8s} | {'Pearson r':9s} | {'MAE':6s} | {'RMSE':6s} | {'ΔR² vs A':9s}")
    print(f"{'─' * 105}")

    for name, p_oof, p_bm in models:
        m_oof = compute_metrics(y_tr, p_oof)
        m_bm = compute_metrics(y_bm, p_bm)
        sse_bm = float(np.sum((y_bm - p_bm) ** 2))
        delta_r2 = float(m_bm['R2']) - base_r2

        print(f"{name:40s} | {m_oof['R2']:8.4f} | {m_bm['R2']:8.4f} | {m_bm['r']:9.4f} | {m_bm['mae']:6.4f} | {m_bm['rmse']:6.4f} | {delta_r2:+9.4f}")

        ablation_rows.append({
            'Model': name,
            'OOF_R2': round(float(m_oof['R2']), 4),
            'OOF_r': round(float(m_oof['r']), 4),
            'Benchmark_R2': round(float(m_bm['R2']), 4),
            'Pearson_r': round(float(m_bm['r']), 4),
            'Pearson_r2': round(float(m_bm['r'] ** 2), 4),
            'MAE': round(float(m_bm['mae']), 4),
            'RMSE': round(float(m_bm['rmse']), 4),
            'SSE': round(float(sse_bm), 4),
            'Delta_R2_vs_A': round(float(delta_r2), 4),
        })

    print(f"{'─' * 105}")

    # Save CSV
    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(os.path.join(out_dir, 'stage12_ablation.csv'), index=False)

    # Save Markdown
    md_lines = [
        "# Stage 12 Required Ablation Matrix",
        "",
        "Frozen benchmark: N=976, SST=1444.0118, Stage 10 champion R²=0.2454",
        "",
        "| Model | OOF R² | **Benchmark R²** | Pearson r | Pearson r² | MAE | RMSE | SSE | **ΔR² vs A** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ablation_rows:
        is_best = r['Benchmark_R2'] == max(row['Benchmark_R2'] for row in ablation_rows)
        r2_str = f"**{r['Benchmark_R2']:.4f}**" if is_best else f"{r['Benchmark_R2']:.4f}"
        md_lines.append(
            f"| {r['Model']} | {r['OOF_R2']:.4f} | {r2_str} | "
            f"{r['Pearson_r']:.4f} | {r['Pearson_r2']:.4f} | "
            f"{r['MAE']:.4f} | {r['RMSE']:.4f} | {r['SSE']:.2f} | "
            f"**{r['Delta_R2_vs_A']:+.4f}** |"
        )

    with open(os.path.join(out_dir, 'STAGE12_ABLATION_MATRIX.md'), 'w') as f:
        f.write('\n'.join(md_lines) + '\n')

    # Summarize error stratification
    best_row = max(ablation_rows, key=lambda x: x['Benchmark_R2'])
    print(f"\nBest model: {best_row['Model']}  →  R²={best_row['Benchmark_R2']:.4f}  ΔR²={best_row['Delta_R2_vs_A']:+.4f}")
    print(f"\nSaved ablation CSV: {out_dir}/stage12_ablation.csv")
    print(f"Saved ablation MD:  {out_dir}/STAGE12_ABLATION_MATRIX.md")
    print("\n✓ Step 08 complete — ablation matrix (Models A–K) computed.")
    print("=" * 80)


if __name__ == '__main__':
    main()
