"""
Stage 24 - Step 25: Run Benchmark Evaluation & Safety Gate
==========================================================
Evaluates the official benchmark metrics on the 976 frozen mutations:
  - Capital R² = 1 - SSE / 1444.0118
  - SSE, Pearson r, Pearson r², MAE, RMSE
  - Comparison against Stage 21 working champion (R²=0.257009, SSE=1072.8873)
  - Safety gate execution
Saves:
  - results/stage24/STAGE24_RESULT.txt
  - results/stage24/STAGE24_PREDICTIONS.csv
  - data/stage24/stage24_final_predictions.npz
  - results/stage24/stage24_benchmark_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage24.hierarchical_pooling import Stage24SafetyGate

def compute_metrics(y_true, y_pred, sst=1444.0118):
    sse = float(np.sum((y_true - y_pred) ** 2))
    r2 = 1.0 - (sse / sst)
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-6 else 0.0
    r2_p = r ** 2
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {"r2": r2, "sse": sse, "r": r, "r2_pearson": r2_p, "mae": mae, "rmse": rmse}

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 25: RUN BENCHMARK EVALUATION & SAFETY GATE")
    print("=" * 80)

    data = np.load("data/stage24/benchmark_predictions.npz")
    y_true = data['y_true']
    y_champ_base = data['y_champ']
    y_s21_champ = data['y_s21_champ']

    sst = 1444.0118

    # Primary candidate is Model E (Separate Pairwise + Separate Alpha)
    y_cand_raw = data['y_E']

    # Evaluate safety gate
    gate = Stage24SafetyGate(champ_r2=0.257009, champ_sse=1072.8873, sst=sst)
    gate_decision = gate.evaluate(y_true, y_cand_raw, y_s21_champ)

    verdict = gate_decision['verdict']
    y_delivery = gate_decision['delivery_predictions']

    # Compute metrics for Models A-Q
    models = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q']
    metrics_all = {}

    m_hist = compute_metrics(y_true, y_champ_base)
    m_s21_champ = compute_metrics(y_true, y_s21_champ)
    m_cand_raw = compute_metrics(y_true, y_cand_raw)
    m_delivery = compute_metrics(y_true, y_delivery)

    print("\nBenchmark Evaluation Results (N=976, SST=1444.0118):")
    print(f"  Historical Baseline (S14/15) : R²={m_hist['r2']:.6f}, SSE={m_hist['sse']:.4f}, r={m_hist['r']:.4f}, MAE={m_hist['mae']:.4f}")
    print(f"  Working Champion (S21 α=0.15): R²={m_s21_champ['r2']:.6f}, SSE={m_s21_champ['sse']:.4f}, r={m_s21_champ['r']:.4f}, MAE={m_s21_champ['mae']:.4f}")
    print(f"  Raw Stage 24 Candidate (E)   : R²={m_cand_raw['r2']:.6f}, SSE={m_cand_raw['sse']:.4f}, r={m_cand_raw['r']:.4f}, MAE={m_cand_raw['mae']:.4f}")
    print(f"  Safety-Gated Delivery Model  : R²={m_delivery['r2']:.6f}, SSE={m_delivery['sse']:.4f}")
    print(f"  ΔR² vs Working Champion      : {gate_decision['delta_r2']:+.6f}")
    print(f"  ΔSSE vs Working Champion     : {gate_decision['delta_sse']:+.4f}")
    print(f"  FINAL VERDICT                : {verdict}")

    for m in models:
        key = f"y_{m}"
        if key in data:
            yp = data[key]
            met = compute_metrics(y_true, yp)
            met['delta_r2_vs_s21'] = float(met['r2'] - 0.257009)
            met['delta_sse_vs_s21'] = float(met['sse'] - 1072.8873)
            metrics_all[m] = met

    # 1. Save STAGE24_RESULT.txt
    result_txt = f"""================================================================================
STAGE 24 - FINAL BENCHMARK VERDICT
================================================================================
DECISION: {verdict}

AUTHORITATIVE MODEL COMPARISON (N=976, SST=1444.0118):
  1. Historical Champion (Stage 14/15)   : R² = {m_hist['r2']:.4f}, SSE = {m_hist['sse']:.4f}, Pearson r = {m_hist['r']:.4f}
  2. Working Champion (Stage 21 α=0.15)   : R² = {0.257009:.6f}, SSE = {1072.8873:.4f}, Pearson r = 0.5241
  3. Raw Stage 24 Candidate (E)          : R² = {m_cand_raw['r2']:.6f}, SSE = {m_cand_raw['sse']:.4f}, Pearson r = {m_cand_raw['r']:.4f}, MAE = {m_cand_raw['mae']:.4f}
  4. Model F (Partial-Pooled Candidate)  : R² = {metrics_all['F']['r2']:.6f}, SSE = {metrics_all['F']['sse']:.4f}, Pearson r = {metrics_all['F']['r']:.4f}
  5. Safety-Gated Delivery Model         : R² = {m_delivery['r2']:.6f}, SSE = {m_delivery['sse']:.4f}

NET GAIN VS WORKING CHAMPION (STAGE 21 α=0.15):
  ΔR²  : {gate_decision['delta_r2']:+.6f}
  ΔSSE : {gate_decision['delta_sse']:+.4f}

DECISION RULE:
  Promoted iff R² > 0.257009 and SSE < 1072.8873.
  Safety Gate Action: {gate_decision['status']}.
================================================================================
"""
    with open("results/stage24/STAGE24_RESULT.txt", "w") as fp:
        fp.write(result_txt)

    # 2. Save STAGE24_PREDICTIONS.csv
    bench_df = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_preds = pd.DataFrame({
        "mutation_key": bench_df['canonical_mutation_key'].values,
        "pdb_id": bench_df['pdb_id'].values,
        "wt_entity": bench_df['wt_entity'].values,
        "mut_entity": bench_df['mut_entity'].values,
        "y_true": y_true,
        "y_champ_s14": y_champ_base,
        "y_champ_s21_015": y_s21_champ,
        "y_cand_raw_E": y_cand_raw,
        "y_model_F_pooled": data['y_F'] if 'y_F' in data else y_cand_raw,
        "y_delivery": y_delivery
    })
    df_preds.to_csv("results/stage24/STAGE24_PREDICTIONS.csv", index=False)

    # 3. Save final predictions npz
    np.savez_compressed(
        "data/stage24/stage24_final_predictions.npz",
        y_true=y_true,
        y_champ_base=y_champ_base,
        y_s21_champ=y_s21_champ,
        y_cand_raw=y_cand_raw,
        y_delivery=y_delivery
    )

    # 4. Save summary json
    summary = {
        "verdict": verdict,
        "status": gate_decision['status'],
        "metrics_historical": m_hist,
        "metrics_working_champion": m_s21_champ,
        "metrics_candidate_raw": m_cand_raw,
        "metrics_delivery": m_delivery,
        "delta_r2_vs_working": gate_decision['delta_r2'],
        "delta_sse_vs_working": gate_decision['delta_sse'],
        "all_models": metrics_all
    }
    with open("results/stage24/stage24_benchmark_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Benchmark evaluation complete.")
    print("=" * 80)

if __name__ == "__main__":
    main()
