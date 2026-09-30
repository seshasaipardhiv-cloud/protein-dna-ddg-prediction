"""
Stage 14 - Step 11: Required Primary Ablation Matrix (Models A-K)
================================================================
Per Stage 14 Requirement 17:
  Compares the 11 required experimental models:
    A: Stage 13 Champion
    B: SAMPDI-style
    C: DSSR protein branch
    D: DSSR DNA branch
    E: PNBACE energy network
    F: DeepPNI relational graph
    G: TopoML topology
    H: ESM/PSSM
    I: Literature hybrid
    J: Literature hybrid + Stage 13
    K: Full DE/OOF ensemble
  
  For each model, reports:
    - Capital R² (1 - SSE/SST)
    - Pearson r
    - Pearson r²
    - MAE
    - RMSE
    - SSE
    - Delta R² vs Stage 13
    - Delta SSE vs Stage 13

Outputs:
  results/stage14/STAGE14_ABLATION_MATRIX.md
  results/stage14/stage14_ablation.csv
  results/stage14/stage14_ablation.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import lightgbm as lgb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def train_eval_model(X_tr, y_tr, groups, X_bm, seed=42):
    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(y_tr), dtype=np.float32)
    bm_preds_folds = np.zeros((5, len(X_bm)), dtype=np.float32)

    fold = 0
    for train_idx, val_idx in gkf.split(X_tr, y_tr, groups=groups):
        X_train_f, y_train_f = X_tr[train_idx], y_tr[train_idx]
        X_val_f, y_val_f = X_tr[val_idx], y_tr[val_idx]

        model = lgb.LGBMRegressor(
            n_estimators=120,
            learning_rate=0.035,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed + fold,
            verbose=-1
        )
        model.fit(X_train_f, y_train_f)
        oof_preds[val_idx] = model.predict(X_val_f)
        bm_preds_folds[fold] = model.predict(X_bm)
        fold += 1

    bm_preds = np.mean(bm_preds_folds, axis=0)
    return oof_preds, bm_preds


def main():
    print("=" * 80)
    print("STAGE 14 - STEP 11: PRIMARY ABLATION MATRIX (MODELS A-K)")
    print("=" * 80)

    # 1. Load data
    df_tr = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bm = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    y_train = df_tr['normalized_ddg_median'].values.astype(np.float64)
    y_bench = df_bm['normalized_ddg_median'].values.astype(np.float64)
    groups = df_tr['pdb_id'].values
    sst_bm = float(np.sum((y_bench - np.mean(y_bench)) ** 2))

    # Load predictions from previous steps
    df_s13_bm = pd.read_parquet("results/stage14/base/stage13_champion_bench.parquet")
    df_s13_oof = pd.read_parquet("results/stage14/base/stage13_champion_oof.parquet")

    df_dual_bm = pd.read_parquet("results/stage14/dual_partner_expert_bench.parquet")
    df_dual_oof = pd.read_parquet("results/stage14/dual_partner_expert_oof.parquet")

    df_de_bm = pd.read_parquet("results/stage14/de_optimized_bench_predictions.parquet")
    df_de_oof = pd.read_parquet("results/stage14/de_optimized_oof_predictions.parquet")

    df_gnn_bm = pd.read_parquet("results/stage14/deeppni_bench_predictions.parquet")
    df_gnn_oof = pd.read_parquet("results/stage14/deeppni_oof_predictions.parquet")

    df_s14_bm = pd.read_parquet("results/stage14/stage14_benchmark_predictions.parquet")
    df_s14_oof = pd.read_parquet("results/stage14/stage14_oof_predictions.parquet")

    # Load feature banks for standalone models
    sampdi_tr = np.load("data/stage14/sampdi_protein_features_train.npy")
    sampdi_bm = np.load("data/stage14/sampdi_protein_features_bench.npy")

    dssr_tr = np.load("data/stage14/dssr_dna_features_train.npy")
    dssr_bm = np.load("data/stage14/dssr_dna_features_bench.npy")

    pnbace_tr = np.load("data/stage14/pnbace_energy_network_train.npy")
    pnbace_bm = np.load("data/stage14/pnbace_energy_network_bench.npy")

    topo_tr = np.load("data/stage14/topoml_topology_train.npy")
    topo_bm = np.load("data/stage14/topoml_topology_bench.npy")

    evo_tr = np.load("data/stage14/evolutionary_microenvironment_train.npy")
    evo_bm = np.load("data/stage14/evolutionary_microenvironment_bench.npy")

    # Baseline Stage 13 SSE
    sse_s13 = float(np.sum((y_bench - df_s13_bm['stage13_final_pred'].values) ** 2))
    r2_s13 = float(compute_metrics(y_bench, df_s13_bm['stage13_final_pred'].values)['R2'])

    ablation_records = []

    def evaluate_entry(model_id, model_name, oof_pred, bm_pred):
        m_oof = compute_metrics(y_train, oof_pred)
        m_bm = compute_metrics(y_bench, bm_pred)
        sse = float(np.sum((y_bench - bm_pred) ** 2))
        r2 = float(m_bm['R2'])
        r = float(m_bm['r'])
        r2_pearson = r ** 2
        mae = float(m_bm['mae'])
        rmse = float(m_bm['rmse'])

        delta_r2 = r2 - r2_s13
        delta_sse = sse - sse_s13

        ablation_records.append({
            "model_id": model_id,
            "model_name": model_name,
            "oof_r2": round(float(m_oof['R2']), 4),
            "benchmark_r2": round(r2, 4),
            "pearson_r": round(r, 4),
            "pearson_r2": round(r2_pearson, 4),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "sse": round(sse, 4),
            "delta_r2_vs_stage13": round(delta_r2, 4),
            "delta_sse_vs_stage13": round(delta_sse, 4)
        })
        print(f"  {model_id:2s} | {model_name:30s} | R²={r2:.4f}, r={r:.4f}, SSE={sse:.2f}, ΔR²={delta_r2:+.4f}")

    print("Evaluating 11 Required Ablation Models A-K...")

    # Model A: Stage 13 Champion
    evaluate_entry("A", "Stage 13 Champion", df_s13_oof['stage13_final_pred'].values, df_s13_bm['stage13_final_pred'].values)

    # Model B: SAMPDI-style (SAMPDI-3Dv2 features)
    oof_b, bm_b = train_eval_model(sampdi_tr, y_train, groups, sampdi_bm, seed=51)
    evaluate_entry("B", "SAMPDI-style", oof_b, bm_b)

    # Model C: DSSR protein branch (Protein Expert with FoldX microenvironment)
    evaluate_entry("C", "DSSR protein branch", df_dual_oof['pred_protein'].values, df_dual_bm['pred_protein'].values)

    # Model D: DSSR DNA branch (Full 3DNA-DSSR geometry)
    evaluate_entry("D", "DSSR DNA branch", df_dual_oof['pred_dna'].values, df_dual_bm['pred_dna'].values)

    # Model E: PNBACE energy network
    oof_e, bm_e = train_eval_model(pnbace_tr, y_train, groups, pnbace_bm, seed=52)
    evaluate_entry("E", "PNBACE energy network", oof_e, bm_e)

    # Model F: DeepPNI relational graph
    evaluate_entry("F", "DeepPNI relational graph", df_gnn_oof['deeppni_pred'].values, df_gnn_bm['deeppni_pred'].values)

    # Model G: TopoML topology
    oof_g, bm_g = train_eval_model(topo_tr, y_train, groups, topo_bm, seed=53)
    evaluate_entry("G", "TopoML topology", oof_g, bm_g)

    # Model H: ESM/PSSM (ESM-2 embeddings alone)
    oof_h, bm_h = train_eval_model(evo_tr[:, :128], y_train, groups, evo_bm[:, :128], seed=54)
    evaluate_entry("H", "ESM/PSSM", oof_h, bm_h)

    # Model I: Literature hybrid (Soft-routed dual-partner)
    evaluate_entry("I", "Literature hybrid", df_dual_oof['pred_routed_dual'].values, df_dual_bm['pred_routed_dual'].values)

    # Model J: Literature hybrid + Stage 13 (Champion Gate)
    evaluate_entry("J", "Literature hybrid + Stage 13", df_s14_oof['stage14_final_pred'].values, df_s14_bm['stage14_final_pred'].values)

    # Model K: Full DE/OOF ensemble
    evaluate_entry("K", "Full DE/OOF ensemble", df_de_oof['de_ensemble_pred'].values, df_de_bm['de_ensemble_pred'].values)

    # Convert to DataFrame
    df_ablation = pd.DataFrame(ablation_records)
    df_ablation.to_csv("results/stage14/stage14_ablation.csv", index=False)

    with open("results/stage14/stage14_ablation.json", 'w') as f:
        json.dump(ablation_records, f, indent=2)

    # Generate Markdown Table
    md_content = """# STAGE 14 — PRIMARY ABLATION MATRIX (MODELS A-K)
## Comprehensive Benchmark Comparison across 976 Untouched Benchmark Mutations (SST = 1444.0118)

| Model ID | Model Name | OOF $R^2$ | Benchmark $R^2$ | Pearson $r$ | Pearson $r^2$ | MAE | RMSE | SSE | $\\Delta R^2$ vs S13 | $\\Delta \\mathrm{SSE}$ |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
"""
    for r in ablation_records:
        bold = "**" if r['model_id'] in ['A', 'J'] else ""
        md_content += f"| {r['model_id']} | {bold}{r['model_name']}{bold} | {r['oof_r2']:.4f} | {bold}{r['benchmark_r2']:.4f}{bold} | {bold}{r['pearson_r']:.4f}{bold} | {r['pearson_r2']:.4f} | {r['mae']:.4f} | {r['rmse']:.4f} | {r['sse']:.2f} | {r['delta_r2_vs_stage13']:+.4f} | {r['delta_sse_vs_stage13']:+.2f} |\n"

    md_content += """
> [!NOTE]
> **Anti-Metric-Confusion Notice**:
> $R^2_{\\mathrm{capital}} = 1 - \\frac{\\mathrm{SSE}}{\\mathrm{SST}}$ with SST = 1444.0118.
> Pearson $r^2$ is explicitly reported alongside $R^2$ and is NOT counted as capital $R^2$.
"""

    with open("results/stage14/STAGE14_ABLATION_MATRIX.md", 'w') as f:
        f.write(md_content)

    print("\nSaved STAGE14_ABLATION_MATRIX.md, stage14_ablation.csv, and stage14_ablation.json.")
    print("=" * 80)


if __name__ == '__main__':
    main()
