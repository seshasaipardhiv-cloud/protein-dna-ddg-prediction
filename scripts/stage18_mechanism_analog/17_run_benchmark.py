"""
Stage 18 - Step 17: Frozen Zero-Shot Benchmark Evaluation
=========================================================
Per Stage 18 Sections 1, 26, & 27:
  1. Evaluates all 976 frozen benchmark mutations once.
  2. Fixed SST = 1444.0118.
  3. Strict metric: Capital R² = 1 - SSE / 1444.0118. Never confuses with Pearson r².
  4. Produces rich per-mutation prediction records:
     - mutation_id, pdb_id, experimental_y
     - champion_prediction, stage18_prediction
     - mechanism_prediction, analog_prediction, pairwise_prediction
     - final_alpha, OOD_score, retrieval_support, dominant_mechanism, mechanism_weights
  5. Saves results/stage18/stage18_predictions.csv and results/stage18/stage18_benchmark_metrics.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 18 - STEP 17: FROZEN ZERO-SHOT BENCHMARK EVALUATION")
    print("=" * 80)

    # 1. Load Data & Predictions
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_bm_streams = pd.read_parquet("data/stage18/stage18_stream_predictions_bench.parquet")

    cand_data = np.load("data/stage18/stage18_final_candidate_pred.npz")
    final_pred = cand_data['final_pred_bm']
    alpha_bm = cand_data['alpha_bm']
    is_ood_bm = cand_data['is_ood_bm']
    gate_weight = float(cand_data['gate_weight'])

    mix_data = np.load("data/stage18/mechanism_mixture_predictions.npz")
    bench_mech_weights = mix_data['bench_weights'] # (976, 8)
    spec_data = np.load("data/stage18/mechanism_specialist_predictions.npz")
    channel_names = spec_data['channel_names']

    analog_feats = np.load("data/stage18/analog_features_bench.npz")['X']
    d1_bm = analog_feats[:, 10]
    supp_bm = analog_feats[:, 15]

    y_true = df_bench['normalized_ddg_median'].values.astype(np.float32)
    champ_pred = df_bm_streams['champion_pred'].values.astype(np.float32)
    mech_pred = df_bm_streams['mechanism_mixture_pred'].values.astype(np.float32)
    analog_pred = df_bm_streams['analog_retrieval_pred'].values.astype(np.float32)
    pw_pred = df_bm_streams['pairwise_pred'].values.astype(np.float32)

    n_samples = len(y_true)
    assert n_samples == 976, f"Expected 976 samples, got {n_samples}"

    # 2. Compute Official Benchmark Metrics
    sst_fixed = 1444.0118

    # Champion baseline
    champ_sse = float(np.sum((y_true - champ_pred) ** 2))
    champ_r2 = 1.0 - (champ_sse / sst_fixed)
    champ_r = float(np.corrcoef(y_true, champ_pred)[0, 1])
    champ_mae = float(np.mean(np.abs(y_true - champ_pred)))
    champ_rmse = float(np.sqrt(np.mean((y_true - champ_pred) ** 2)))

    # Stage 18 Final
    final_sse = float(np.sum((y_true - final_pred) ** 2))
    final_r2 = 1.0 - (final_sse / sst_fixed)
    final_r = float(np.corrcoef(y_true, final_pred)[0, 1])
    final_r2_pearson = final_r ** 2
    final_mae = float(np.mean(np.abs(y_true - final_pred)))
    final_rmse = float(np.sqrt(np.mean((y_true - final_pred) ** 2)))

    delta_sse = final_sse - champ_sse
    delta_r2 = final_r2 - champ_r2

    print(f"Operational Champion Reference:")
    print(f"  Capital R²: {champ_r2:.4f}, SSE: {champ_sse:.4f}, r: {champ_r:.4f}, MAE: {champ_mae:.4f}")

    print(f"\nStage 18 Delivery Benchmark Evaluation:")
    print(f"  Capital R²:    {final_r2:.4f} (ΔR²: {delta_r2:+.4f})")
    print(f"  SSE:           {final_sse:.4f} (ΔSSE: {delta_sse:+.4f})")
    print(f"  Pearson r:     {final_r:.4f}")
    print(f"  Pearson r²:    {final_r2_pearson:.4f}")
    print(f"  MAE:           {final_mae:.4f}")
    print(f"  RMSE:          {final_rmse:.4f}")
    print(f"  Fixed SST:     {sst_fixed:.4f}")
    print(f"  Gate Weight:   {gate_weight:.1f}")

    # 3. Assemble Rich Per-Mutation Prediction CSV
    dominant_mech_idx = np.argmax(bench_mech_weights, axis=1)
    dominant_mech_name = [channel_names[idx] for idx in dominant_mech_idx]

    pred_df = pd.DataFrame({
        "mutation_id": df_bench['mutation_id'],
        "pdb_id": df_bench['pdb_id'],
        "experimental_y": y_true,
        "champion_prediction": champ_pred,
        "stage18_prediction": final_pred,
        "mechanism_prediction": mech_pred,
        "analog_prediction": analog_pred,
        "pairwise_prediction": pw_pred,
        "final_alpha": alpha_bm,
        "OOD_score": d1_bm,
        "is_ood": is_ood_bm,
        "retrieval_support": supp_bm,
        "dominant_mechanism": dominant_mech_name,
        "prediction_delta": final_pred - champ_pred
    })

    # Add 8 mechanism weights
    for s_idx, ch in enumerate(channel_names):
        pred_df[f"w_{ch}"] = bench_mech_weights[:, s_idx]

    csv_path = "results/stage18/stage18_predictions.csv"
    pred_df.to_csv(csv_path, index=False)

    metrics = {
        "benchmark_samples": n_samples,
        "SST": sst_fixed,
        "champion_SSE": round(champ_sse, 4),
        "champion_R2": round(champ_r2, 4),
        "champion_r": round(champ_r, 4),
        "champion_MAE": round(champ_mae, 4),
        "champion_RMSE": round(champ_rmse, 4),
        "final_SSE": round(final_sse, 4),
        "final_R2": round(final_r2, 4),
        "final_r": round(final_r, 4),
        "final_r2_pearson": round(final_r2_pearson, 4),
        "final_MAE": round(final_mae, 4),
        "final_RMSE": round(final_rmse, 4),
        "delta_SSE": round(delta_sse, 4),
        "delta_R2": round(delta_r2, 4),
        "gate_weight": gate_weight
    }

    with open("results/stage18/stage18_benchmark_metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved detailed prediction records to {csv_path} and metrics to results/stage18/stage18_benchmark_metrics.json")
    print("=" * 80)


if __name__ == '__main__':
    main()
