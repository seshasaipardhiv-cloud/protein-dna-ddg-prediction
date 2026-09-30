"""
Stage 19 - Step 21: Run Frozen Zero-Shot Benchmark Evaluation
============================================================
Per Stage 19 Sections 41, 43, 44, 46, 48:
Evaluates Stage 19 final candidate on the frozen 976-mutation zero-shot benchmark:
  1. Computes Capital R² = 1 - SSE/SST (SST = 1444.0118).
  2. Computes Pearson r, Pearson r², MAE, RMSE, SSE, ΔR², ΔSSE vs Champion.
  3. Outputs results/stage19/STAGE19_PREDICTIONS.csv with complete Section 46 fields.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 19 - STEP 21: RUN FROZEN BENCHMARK EVALUATION")
    print("=" * 80)

    # 1. Load Data
    df_champ_bench = pd.read_parquet("results/stage19/base/stage14_champion_bench.parquet")
    df_bench_raw = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    y_true = df_champ_bench['y_true'].values
    y_champ = df_champ_bench['stage14_final_pred'].values

    data_cand = np.load("data/stage19/stage19_final_candidate_pred.npz")
    y_final = data_cand['bench_final']
    y_raw = data_cand['bench_raw']

    sst = 1444.0118
    n_samples = len(y_true)
    assert n_samples == 976, f"Expected 976 mutations, got {n_samples}"

    # Metrics
    sse_champ = np.sum((y_true - y_champ) ** 2)
    r2_champ = 1.0 - (sse_champ / sst)
    r_champ = np.corrcoef(y_true, y_champ)[0, 1]

    sse_final = np.sum((y_true - y_final) ** 2)
    r2_final = 1.0 - (sse_final / sst)
    r_final = np.corrcoef(y_true, y_final)[0, 1]
    r2_pearson_final = r_final ** 2
    mae_final = np.mean(np.abs(y_true - y_final))
    rmse_final = np.sqrt(np.mean((y_true - y_final) ** 2))

    delta_r2 = r2_final - r2_champ
    delta_sse = sse_final - sse_champ

    print("\nBenchmark Evaluation Results (N=976):")
    print(f"  Stage 14/15 Champion : R² = {r2_champ:.4f}, r = {r_champ:.4f}, SSE = {sse_champ:.4f}")
    print(f"  Stage 19 Final Model : R² = {r2_final:.4f}, r = {r_final:.4f}, SSE = {sse_final:.4f}")
    print(f"  ΔR² vs Champion      : {delta_r2:+.4f}")
    print(f"  ΔSSE vs Champion     : {delta_sse:+.4f}")
    print(f"  Pearson r            : {r_final:.4f}")
    print(f"  Pearson r²           : {r2_pearson_final:.4f}")
    print(f"  MAE                  : {mae_final:.4f}")
    print(f"  RMSE                 : {rmse_final:.4f}")

    # Section 46 Required Interpretability Table
    edits_bench = np.load("data/stage19/graph_edits_bench.npz")['X_edits']
    energy_bench = np.load("data/stage19/energy_features_bench.npz")['E_feats']
    resp_bench = np.load("data/stage19/complex_context_bench.npz")['response_field']

    df_preds = pd.DataFrame({
        "mutation_id": df_bench_raw.get('canonical_mutation_key', df_bench_raw.index),
        "PDB": df_bench_raw.get('pdb_id', df_bench_raw.get('PDB', 'UNK')),
        "WT": df_bench_raw.get('wt_entity', 'UNK'),
        "MUT": df_bench_raw.get('mut_entity', 'UNK'),
        "y_true": y_true,
        "champion_pred": y_champ,
        "stage19_pred": y_final,
        "pred_delta": y_final - y_champ,
        "graph_edit_magnitude": np.linalg.norm(edits_bench, axis=1),
        "dE_elec": energy_bench[:, 0],
        "dE_hbond": energy_bench[:, 1],
        "dE_vdw": energy_bench[:, 2],
        "dE_solv": energy_bench[:, 3],
        "dE_pack": energy_bench[:, 4],
        "dE_stack": energy_bench[:, 5],
        "dE_geom": energy_bench[:, 6],
        "dE_topo": energy_bench[:, 7],
        "resp_charge": resp_bench[:, 0],
        "resp_packing": resp_bench[:, 1],
        "resp_HB": resp_bench[:, 2],
        "resp_stacking": resp_bench[:, 3],
        "resp_solvation": resp_bench[:, 4],
        "resp_geometry": resp_bench[:, 5],
        "ood_score": np.linalg.norm(edits_bench[:, :16], axis=1) / 10.0 # Normalized chemistry edit distance
    })

    pred_csv_path = "results/stage19/STAGE19_PREDICTIONS.csv"
    df_preds.to_csv(pred_csv_path, index=False)
    print(f"Saved complete prediction table with Section 46 fields to {pred_csv_path}")

    metrics = {
        "benchmark_samples": n_samples,
        "SST": float(sst),
        "champion_R2": float(r2_champ),
        "champion_SSE": float(sse_champ),
        "champion_r": float(r_champ),
        "final_R2": float(r2_final),
        "final_SSE": float(sse_final),
        "final_r": float(r_final),
        "final_r2_pearson": float(r2_pearson_final),
        "final_MAE": float(mae_final),
        "final_RMSE": float(rmse_final),
        "delta_R2": float(delta_r2),
        "delta_SSE": float(delta_sse),
        "status": "BENCHMARK_EVALUATION_COMPLETE"
    }

    out_path = "results/stage19/stage19_benchmark_metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved benchmark metrics to {out_path}.")
    print("=" * 80)


if __name__ == "__main__":
    main()
