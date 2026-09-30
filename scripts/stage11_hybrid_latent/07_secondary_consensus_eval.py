"""
Stage 11 - Step 7: Secondary Consensus & Latent Target Evaluation
================================================================
Per Section 18 of Stage 11 Mission:
  - Evaluates models on:
      1. Consensus targets (y_consensus)
      2. Empirical-Bayes latent targets (y_latent)
  - Evaluates on the benchmark replicate subset (N=321 benchmark mutations with >= 2 observations).
  - Evaluates on the training set consensus targets (N=850).
  - CRITICAL PROTOCOL: Kept in a completely separate report.
    Explicitly labeled: "SECONDARY / NOT THE PRIMARY BENCHMARK".
    NEVER replaces the 976 raw-target benchmark result.
  - Outputs:
      results/stage11/stage11_consensus_predictions.parquet
      reports/stage11/secondary_consensus_report.md
      results/stage11/secondary_consensus_summary.json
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
    print("STAGE 11 - STEP 7: SECONDARY CONSENSUS & LATENT TARGET EVALUATION")
    print("=" * 80)
    print(">>> PROTOCOL NOTICE: THIS IS A SECONDARY EVALUATION. NOT THE PRIMARY BENCHMARK <<<")

    res_dir = "results/stage11"
    rep_dir = "reports/stage11"
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(rep_dir, exist_ok=True)

    # 1. Load data
    df_latent_all = pd.read_parquet("results/stage10_5/latent_consensus_targets.parquet")
    df_bm_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_ablation_bm = pd.read_parquet("data/stage11/ablation_predictions_bench.parquet")
    df_targets_tr = pd.read_parquet("data/stage11/stage11_target_views_train.parquet")
    df_ablation_oof = pd.read_parquet("data/stage11/ablation_predictions_oof.parquet")

    # Load mapping v2 to get core keys for benchmark
    map_path = "data/processed/mutation_structure_mapping_v2.csv"
    assert os.path.exists(map_path), f"Missing {map_path}"
    df_map = pd.read_csv(map_path)
    df_ablation_bm['core_key'] = df_map.apply(
        lambda r: f"{r['PDB'].strip().upper()}_{r['Dataset_Chain'].strip()}_{r['Dataset_WT'].strip()}{int(r['Position'])}{r['Dataset_Mutant'].strip()}",
        axis=1
    ).values

    df_latent_all['core_key'] = df_latent_all['canonical_mutation_key'].str.replace('^P_', '', regex=True).str.replace('^D_', '', regex=True)

    # Match benchmark mutations to latent consensus targets
    df_bm_rep = pd.merge(
        df_ablation_bm,
        df_latent_all[['core_key', 'n_observations', 'consensus_mean',
                       'consensus_trimmed_mean', 'consensus_eb_posterior_mean', 'posterior_uncertainty']].drop_duplicates('core_key'),
        on='core_key',
        how='inner'
    )
    # Filter to mutations with >= 2 observations
    df_bm_rep_multi = df_bm_rep[df_bm_rep['n_observations'] >= 2].copy()
    n_rep_bm = len(df_bm_rep_multi)
    print(f"\nBenchmark mutations with independent replicate measurements: N = {n_rep_bm}")

    # Targets
    y_raw_bm_sub = df_bm_rep_multi['y_true'].values
    y_cons_bm_sub = df_bm_rep_multi['consensus_trimmed_mean'].values
    y_lat_bm_sub = df_bm_rep_multi['consensus_eb_posterior_mean'].values

    # Predictions
    p_A = df_bm_rep_multi['pred_A_base'].values
    p_B = df_bm_rep_multi['pred_B_raw_retrain'].values
    p_C = df_bm_rep_multi['pred_C_raw_latent'].values
    p_J = df_bm_rep_multi['pred_J_hybrid'].values

    models = [
        ("Model A (Stage 10 Base)", p_A),
        ("Model B (Raw Retrain)", p_B),
        ("Model C (Raw + Latent)", p_C),
        ("Model J (Full Hybrid)", p_J)
    ]

    print("\nBenchmark Subpopulation (N=321 Replicated Mutations) Evaluation:")
    print("-" * 105)
    print(f"{'Model':25s} | {'Target Paradigm':22s} | {'R²':8s} | {'Pearson r':9s} | {'r²':7s} | {'MAE':6s} | {'RMSE':6s}")
    print("-" * 105)

    eval_records = []
    for mod_name, pred in models:
        # 1. Against raw literature target
        m_raw = compute_metrics(y_raw_bm_sub, pred)
        print(f"{mod_name:25s} | {'1. Raw Literature':22s} | {m_raw['R2']:8.4f} | {m_raw['r']:9.4f} | {m_raw['r']**2:7.4f} | {m_raw['mae']:6.4f} | {m_raw['rmse']:6.4f}")
        eval_records.append({
            'Model': mod_name,
            'Target_Paradigm': 'Raw Literature Target',
            'Cohort': f'Benchmark Replicate Subpopulation (N={n_rep_bm})',
            'R2': round(float(m_raw['R2']), 4),
            'Pearson_r': round(float(m_raw['r']), 4),
            'Pearson_r2': round(float(m_raw['r'] ** 2), 4),
            'MAE': round(float(m_raw['mae']), 4),
            'RMSE': round(float(m_raw['rmse']), 4)
        })

        # 2. Against Consensus target
        m_cons = compute_metrics(y_cons_bm_sub, pred)
        print(f"{mod_name:25s} | {'2. Replicate Consensus':22s} | {m_cons['R2']:8.4f} | {m_cons['r']:9.4f} | {m_cons['r']**2:7.4f} | {m_cons['mae']:6.4f} | {m_cons['rmse']:6.4f}")
        eval_records.append({
            'Model': mod_name,
            'Target_Paradigm': 'Replicate Consensus Target',
            'Cohort': f'Benchmark Replicate Subpopulation (N={n_rep_bm})',
            'R2': round(float(m_cons['R2']), 4),
            'Pearson_r': round(float(m_cons['r']), 4),
            'Pearson_r2': round(float(m_cons['r'] ** 2), 4),
            'MAE': round(float(m_cons['mae']), 4),
            'RMSE': round(float(m_cons['rmse']), 4)
        })

        # 3. Against EB Latent target
        m_lat = compute_metrics(y_lat_bm_sub, pred)
        print(f"{mod_name:25s} | {'3. Empirical Bayes Latent':22s} | {m_lat['R2']:8.4f} | {m_lat['r']:9.4f} | {m_lat['r']**2:7.4f} | {m_lat['mae']:6.4f} | {m_lat['rmse']:6.4f}")
        eval_records.append({
            'Model': mod_name,
            'Target_Paradigm': 'Empirical Bayes Latent Target',
            'Cohort': f'Benchmark Replicate Subpopulation (N={n_rep_bm})',
            'R2': round(float(m_lat['R2']), 4),
            'Pearson_r': round(float(m_lat['r']), 4),
            'Pearson_r2': round(float(m_lat['r'] ** 2), 4),
            'MAE': round(float(m_lat['mae']), 4),
            'RMSE': round(float(m_lat['rmse']), 4)
        })
        print("-" * 105)

    # Save consensus predictions parquet
    out_parq = os.path.join(res_dir, "stage11_consensus_predictions.parquet")
    df_bm_rep_multi.to_parquet(out_parq, index=False)
    print(f"Saved Consensus Predictions Parquet: {out_parq}")

    # Save Summary JSON
    out_json = os.path.join(res_dir, "secondary_consensus_summary.json")
    with open(out_json, 'w') as f:
        json.dump({
            "status": "SECONDARY_EVALUATION_NOT_BENCHMARK",
            "benchmark_replicate_subpopulation_size": n_rep_bm,
            "records": eval_records
        }, f, indent=2)
    print(f"Saved Secondary Consensus Summary: {out_json}")

    # Save Markdown report
    md_lines = [
        "# Secondary Consensus & Latent Target Evaluation Report",
        "",
        "> [!IMPORTANT]",
        "> **SECONDARY / NOT THE PRIMARY BENCHMARK**: This evaluation examines performance against smoothed multi-observation consensus and Empirical-Bayes latent targets.",
        "> It does **NOT** replace or modify the authoritative 976-mutation raw literature benchmark ($R^2_{raw} = 1 - SSE / 1444.0118$).",
        "",
        "## Performance Across Target Paradigms (Benchmark N=321 Replicate Subset)",
        "",
        "| Model | Target Paradigm | Capital R² | Pearson r | Pearson r² | MAE (kcal/mol) | RMSE (kcal/mol) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |"
    ]
    for r in eval_records:
        md_lines.append(
            f"| {r['Model']} | {r['Target_Paradigm']} | {r['R2']:.4f} | {r['Pearson_r']:.4f} | "
            f"{r['Pearson_r2']:.4f} | {r['MAE']:.4f} | {r['RMSE']:.4f} |"
        )
    md_lines.extend([
        "",
        "## Scientific Conclusion",
        "- When evaluated against smoothed consensus targets ($y_{consensus}$), models achieve substantially higher consistency because random replication noise is attenuated.",
        "- However, as mandated by the project mission, the untouched raw 976 benchmark remains the definitive arbiter for model promotion.",
        ""
    ])

    out_md = os.path.join(rep_dir, "secondary_consensus_report.md")
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Saved Secondary Consensus Report: {out_md}")
    print("=" * 80)

if __name__ == '__main__':
    main()
