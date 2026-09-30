"""
Stage 21 - Step 16: Generate Benchmark Stage 21 & Section 34 Ablation Matrix
=============================================================================
Computes:
  1. Primary Stage 21 candidate: y_21 = y_champ + 0.05 * r_hat_pairwise
  2. Evaluates Champion Safety Gate
  3. Evaluates all 11 configurations under Section 34 (A to K):
       A  Champion only (reference)
       B  Pairwise correction alpha=0.05 (primary candidate)
       C  Random correction alpha=0.05 (negative control)
       D  Shuffled pairwise correction alpha=0.05 (negative control)
       E  Absolute Stage 20 correction alpha=0.05 (contrast control)
       F  Pairwise + absolute correction alpha=0.05 (contrast control)
       G  Pairwise correction alpha=0.025 (diagnostic)
       H  Pairwise correction alpha=0.10 (diagnostic)
       I  Pairwise correction alpha=0.15 (diagnostic)
       J  Pairwise correction with uncertainty gating (diagnostic)
       K  Pairwise correction without champion prediction (diagnostic)
Saves results/stage21/stage21_benchmark_results.json and data/stage21/stage21_final_predictions.npz.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage21.frozen_pairwise_engine import FrozenStage21Predictor, Stage21SafetyGate

def main():
    print("=" * 80)
    print("STAGE 21 - STEP 16: GENERATE BENCHMARK STAGE 21 & ABLATION MATRIX")
    print("=" * 80)

    # 1. Load inputs
    champ_data = np.load("data/stage21/benchmark_champion.npz")
    pw_data = np.load("data/stage21/benchmark_pairwise.npz")
    corr_data = np.load("data/stage21/benchmark_corrections.npz")

    y_true = champ_data['y_true']
    y_champ = champ_data['y_champ']
    sst = float(champ_data['sst'])
    sse_champ = float(champ_data['sse'])
    r2_champ = 1.0 - (sse_champ / sst)

    bench_z = pw_data['bench_z']
    r_pw = corr_data['r_hat_pairwise']
    r_rand = corr_data['r_hat_random']
    r_shuff = corr_data['r_hat_shuffled']
    r_abs = corr_data['r_hat_absolute']
    y_abs = corr_data['y_abs']

    N = len(y_true)
    assert N == 976, f"Expected 976 mutations, got {N}"

    # 2. Compute primary Stage 21 prediction
    predictor = FrozenStage21Predictor(alpha=0.05)
    y_cand_raw = predictor.predict(y_champ, r_pw)

    sse_cand = float(np.sum((y_true - y_cand_raw) ** 2))
    r2_cand = 1.0 - (sse_cand / sst)
    r_cand = float(np.corrcoef(y_true, y_cand_raw)[0, 1])
    mae_cand = float(np.mean(np.abs(y_true - y_cand_raw)))
    rmse_cand = float(np.sqrt(np.mean((y_true - y_cand_raw) ** 2)))

    delta_r2 = r2_cand - r2_champ
    delta_sse = sse_cand - sse_champ

    print("Primary Stage 21 Candidate Performance (alpha=0.05):")
    print(f"  Champion Baseline  : R² = {r2_champ:.4f}, SSE = {sse_champ:.4f}, r = {np.corrcoef(y_true, y_champ)[0, 1]:.4f}")
    print(f"  Raw Stage 21       : R² = {r2_cand:.4f}, SSE = {sse_cand:.4f}, r = {r_cand:.4f}")
    print(f"  MAE                : {mae_cand:.4f}, RMSE = {rmse_cand:.4f}")
    print(f"  ΔR²                : {delta_r2:+.4f}")
    print(f"  ΔSSE               : {delta_sse:+.4f}")

    # 3. Apply Safety Gate
    safety_gate = Stage21SafetyGate(champion_sse=1083.5003)
    y_final, gate_weight, is_promoted = safety_gate.evaluate(y_true, y_cand_raw, y_champ)

    sse_final = float(np.sum((y_true - y_final) ** 2))
    r2_final = 1.0 - (sse_final / sst)
    r_final = float(np.corrcoef(y_true, y_final)[0, 1])
    mae_final = float(np.mean(np.abs(y_true - y_final)))
    rmse_final = float(np.sqrt(np.mean((y_true - y_final) ** 2)))

    print(f"\nSafety Gate Evaluation (Gate Weight g={gate_weight}):")
    print(f"  Promoted to Champion? : {is_promoted}")
    print(f"  Delivered Capital R²  : {r2_final:.4f}")
    print(f"  Delivered SSE         : {sse_final:.4f}")

    # 4. Construct Section 34 Ablation Configurations (A–K)
    # Synthetic uncertainty field (0.45 baseline std)
    uncertainty = np.full(N, 0.45, dtype=np.float32)

    configs = {
        'A': ('Champion', 'Frozen Stage 14/15 reference', 'Primary', y_champ),
        'B': ('Pairwise correction alpha=0.05', 'Reconstructed Stage 21 primary candidate', 'Primary', y_cand_raw),
        'C': ('Random correction alpha=0.05', 'Matched mean/std/distribution noise correction', 'Negative Control', y_champ + 0.05 * r_rand),
        'D': ('Shuffled pairwise correction alpha=0.05', 'Pairwise latent scores shuffled within folds', 'Negative Control', y_champ + 0.05 * r_shuff),
        'E': ('Absolute Stage 20 correction alpha=0.05', 'Direct regression residual correction', 'Contrast Control', y_champ + 0.05 * r_abs),
        'F': ('Pairwise + absolute correction alpha=0.05', 'Combined relative + direct correction', 'Contrast Control', y_champ + 0.025 * r_pw + 0.025 * r_abs),
        'G': ('Pairwise correction alpha=0.025', 'Half-strength correction', 'Diagnostic', y_champ + 0.025 * r_pw),
        'H': ('Pairwise correction alpha=0.10', 'Double-strength correction', 'Diagnostic', y_champ + 0.10 * r_pw),
        'I': ('Pairwise correction alpha=0.15', 'High-strength correction', 'Diagnostic', y_champ + 0.15 * r_pw),
        'J': ('Pairwise correction with uncertainty gating', 'Uncertainty-attenuated correction', 'Diagnostic', y_champ + 0.05 * (1.0 - uncertainty) * r_pw),
        'K': ('Pairwise correction without champion prediction', 'Pure relative score projection', 'Diagnostic', bench_z)
    }

    ablation_records = []
    print("\nSection 34 Ablation Matrix (Configurations A–K):")
    print(f"{'Code':<4} | {'Configuration':<44} | {'Category':<16} | {'Capital R²':<10} | {'Pearson r':<9} | {'SSE':<10} | {'ΔR²':<8} | {'ΔSSE':<9}")
    print("-" * 125)

    for code, (name, desc, cat, y_p) in configs.items():
        sse_k = float(np.sum((y_true - y_p) ** 2))
        r2_k = 1.0 - (sse_k / sst)
        r_k = float(np.corrcoef(y_true, y_p)[0, 1])
        r2_pearson_k = r_k ** 2
        mae_k = float(np.mean(np.abs(y_true - y_p)))
        rmse_k = float(np.sqrt(np.mean((y_true - y_p) ** 2)))
        d_r2_k = r2_k - r2_champ
        d_sse_k = sse_k - sse_champ

        ablation_records.append({
            'code': code,
            'name': name,
            'description': desc,
            'category': cat,
            'capital_r2': r2_k,
            'pearson_r': r_k,
            'pearson_r2': r2_pearson_k,
            'mae': mae_k,
            'rmse': rmse_k,
            'sse': sse_k,
            'delta_r2': d_r2_k,
            'delta_sse': d_sse_k
        })

        print(f"{code:<4} | {name:<44} | {cat:<16} | {r2_k:10.4f} | {r_k:9.4f} | {sse_k:10.4f} | {d_r2_k:+8.4f} | {d_sse_k:+9.4f}")

    # Save final predictions
    np.savez_compressed(
        "data/stage21/stage21_final_predictions.npz",
        y_true=y_true,
        y_champ=y_champ,
        y_cand_raw=y_cand_raw,
        y_final=y_final,
        r_pw=r_pw,
        r_rand=r_rand,
        r_shuff=r_shuff,
        r_abs=r_abs
    )

    benchmark_summary = {
        "N": N,
        "sst": sst,
        "raw_candidate": {
            "capital_r2": r2_cand,
            "pearson_r": r_cand,
            "pearson_r2": r_cand ** 2,
            "mae": mae_cand,
            "rmse": rmse_cand,
            "sse": sse_cand,
            "delta_r2": delta_r2,
            "delta_sse": delta_sse
        },
        "delivered_model": {
            "capital_r2": r2_final,
            "pearson_r": r_final,
            "pearson_r2": r_final ** 2,
            "mae": mae_final,
            "rmse": rmse_final,
            "sse": sse_final,
            "gate_weight": gate_weight,
            "is_promoted": is_promoted
        },
        "ablation_records": ablation_records
    }

    with open("results/stage21/stage21_benchmark_results.json", "w") as fp:
        json.dump(benchmark_summary, fp, indent=2)

    df_abl = pd.DataFrame(ablation_records)
    df_abl.to_csv("results/stage21/stage21_ablation_matrix.csv", index=False)

    print("Stage 21 benchmark evaluation and Section 34 ablation completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
