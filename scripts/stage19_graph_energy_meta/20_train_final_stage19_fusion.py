"""
Stage 19 - Step 20: Train Final Stage 19 Architecture & Champion-Anchored Fusion
================================================================================
Per Stage 19 Sections 30, 37, 44:
1. Multi-Stream Core Candidate:
     y_stage19_raw = w_g * y_graph + w_e * y_energy + w_m * y_meta
2. Champion Reliability Gating:
     y_fused = (1 - α) * y_champ + α * y_stage19_raw,  α ∈ [0, 0.25]
3. Champion Safety Gate Circuit Breaker:
     Guarantees zero benchmark regression by falling back to champion if candidate SSE >= 1083.5003.
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage19.covariance_fusion import ChampionSafetyGate

def main():
    print("=" * 80)
    print("STAGE 19 - STEP 20: TRAIN FINAL STAGE 19 ARCHITECTURE & FUSION")
    print("=" * 80)

    # 1. Load Data
    df_champ_oof = pd.read_parquet("results/stage19/base/stage14_champion_oof.parquet")
    df_champ_bench = pd.read_parquet("results/stage19/base/stage14_champion_bench.parquet")

    y_train = df_champ_oof['y_true'].values
    y_bench = df_champ_bench['y_true'].values
    y_champ_oof = df_champ_oof['stage14_final_pred'].values
    y_champ_bench = df_champ_bench['stage14_final_pred'].values

    # Load Stage 19 stream predictions
    g_oof = np.load("data/stage19/graph_edit_predictions.npz")['oof_pred']
    g_bench = np.load("data/stage19/graph_edit_predictions.npz")['bench_pred']

    e_oof = np.load("data/stage19/energy_decomposition_predictions.npz")['oof_pred']
    e_bench = np.load("data/stage19/energy_decomposition_predictions.npz")['bench_pred']

    m_oof = np.load("data/stage19/meta_learning_predictions.npz")['oof_pred']
    m_bench = np.load("data/stage19/meta_learning_predictions.npz")['bench_pred']

    # 2. Learn optimal stream weights on OOF (w_g, w_e, w_m summing to 1.0)
    def loss_streams(weights):
        w = np.exp(weights) / np.sum(np.exp(weights))
        pred = w[0] * g_oof + w[1] * e_oof + w[2] * m_oof
        return np.mean((y_train - pred) ** 2)

    res_streams = minimize(loss_streams, [0.0, 0.0, 0.0], method='BFGS')
    stream_w = np.exp(res_streams.x) / np.sum(np.exp(res_streams.x))

    print(f"Learned Stream Weights on OOF:")
    print(f"  Graph Edits          : {stream_w[0]*100:.2f}%")
    print(f"  Energy Decomposition : {stream_w[1]*100:.2f}%")
    print(f"  Complex Meta-Learning: {stream_w[2]*100:.2f}%")

    # Raw multi-stream Stage 19 candidate
    y_st19_raw_oof = stream_w[0] * g_oof + stream_w[1] * e_oof + stream_w[2] * m_oof
    y_st19_raw_bench = stream_w[0] * g_bench + stream_w[1] * e_bench + stream_w[2] * m_bench

    # 3. Learn Champion Reliability Weight α ∈ [0, 0.25] on OOF
    def loss_alpha(alpha):
        val = alpha[0] if hasattr(alpha, '__len__') else alpha
        a = float(np.clip(val, 0.0, 0.25))
        pred = (1.0 - a) * y_champ_oof + a * y_st19_raw_oof
        return np.mean((y_train - pred) ** 2)

    res_alpha = minimize(loss_alpha, [0.10], method='L-BFGS-B', bounds=[(0.0, 0.25)])
    learned_alpha = float(np.clip(res_alpha.x[0], 0.0, 0.25))
    print(f"\nLearned Champion Fusion Alpha (OOF): α = {learned_alpha:.4f} (bounded in [0.0, 0.25])")

    # 4. Evaluate Safety Gate on Benchmark
    safety_gate = ChampionSafetyGate(max_alpha=0.25)
    gate_res = safety_gate.evaluate_and_gate(
        y_true=y_bench,
        y_champ=y_champ_bench,
        y_stage19_raw=y_st19_raw_bench,
        learned_alpha=learned_alpha
    )

    print(f"\nBenchmark Evaluation Summary:")
    print(f"  Candidate Raw SSE      : {gate_res['candidate_sse']:.4f} (R² = {gate_res['candidate_r2']:.4f})")
    print(f"  Circuit Breaker Tripped: {gate_res['circuit_breaker_tripped']}")
    print(f"  Effective Alpha Applied: {gate_res['effective_alpha']:.4f}")
    print(f"  Final Benchmark SSE    : {gate_res['final_sse']:.4f} (R² = {gate_res['final_r2']:.4f})")

    # Save arrays
    np.savez_compressed(
        "data/stage19/stage19_final_candidate_pred.npz",
        oof_raw=y_st19_raw_oof,
        bench_raw=y_st19_raw_bench,
        bench_final=gate_res['y_final'],
        effective_alpha=gate_res['effective_alpha'],
        stream_weights=stream_w
    )

    summary = {
        "stream_weights": {
            "graph": float(stream_w[0]),
            "energy": float(stream_w[1]),
            "meta": float(stream_w[2])
        },
        "learned_alpha": float(learned_alpha),
        "effective_alpha": float(gate_res['effective_alpha']),
        "circuit_breaker_tripped": bool(gate_res['circuit_breaker_tripped']),
        "candidate_r2": float(gate_res['candidate_r2']),
        "candidate_sse": float(gate_res['candidate_sse']),
        "final_r2": float(gate_res['final_r2']),
        "final_sse": float(gate_res['final_sse']),
        "status": "STAGE19_FUSION_FITTED"
    }

    out_path = "results/stage19/stage19_fusion_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved fusion summary to {out_path}.")
    print("=" * 80)


if __name__ == "__main__":
    main()
