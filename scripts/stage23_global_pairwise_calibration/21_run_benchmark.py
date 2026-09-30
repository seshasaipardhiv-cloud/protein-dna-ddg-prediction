"""
Stage 23 - Step 21: Run Benchmark Evaluation & Build Ablation Matrix
====================================================================
Evaluates the official Section 34 Ablation Matrix (Models A through N)
on the permanently frozen 976-mutation zero-shot benchmark (SST=1444.0118).
Applies the Stage 23 dual-threshold safety gate.
Saves:
  - results/stage23/stage23_benchmark_results.json
  - results/stage23/STAGE23_ABLATION_MATRIX.md
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage23.calibration_engine import Stage23SafetyGate

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 21: RUN BENCHMARK EVALUATION & ABLATION MATRIX")
    print("=" * 80)

    # 1. Load benchmark targets
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    y_true = df_bench['normalized_ddg_median'].values.astype(np.float64)
    N = len(y_true)
    SST = 1444.0118

    # 2. Load predictions
    data_preds = np.load("data/stage23/benchmark_predictions.npz")

    # Working champion reference (Stage 21 alpha=0.15)
    y_s21_champ = data_preds['C'].astype(np.float64)
    sse_s21 = float(np.sum((y_true - y_s21_champ) ** 2))
    r2_s21 = 1.0 - (sse_s21 / SST)

    configs = {
        'A': ('Stage 14/15 Champion', 'Baseline', 'Official pre-pairwise champion reference', data_preds['A']),
        'B': ('Stage 21 alpha=0.05', 'Baseline', 'Stage 21 primary frozen baseline', data_preds['B']),
        'C': ('Stage 21 alpha=0.15 diagnostic', 'Historical', 'Stage 21 historical diagnostic reference', data_preds['C']),
        'D': ('OOF-optimal scalar alpha*', 'Primary', 'Continuous least-squares alpha on training OOF', data_preds['D']),
        'E': ('Foldwise-shrunk scalar alpha', 'Primary', 'Foldwise-regularized shrinkage scalar alpha', data_preds['E']),
        'F': ('Global monotonic spline', 'Nonlinear', 'Zero-anchored monotonic cubic spline g(p)', data_preds['F']),
        'G': ('Global isotonic correction', 'Nonlinear', 'Zero-anchored non-parametric isotonic step function', data_preds['G']),
        'H': ('Global piecewise linear correction', 'Nonlinear', 'Constrained piecewise linear with saturation bounds', data_preds['H']),
        'I': ('Global low-degree GAM', 'Nonlinear', 'Natural spline GAM with Ridge regularization', data_preds['I']),
        'J': ('2D correction: pairwise + champion', 'Nonlinear', 'Bilinear 2D surface g(p, y_champ)', data_preds['J']),
        'K': ('Piecewise linear + orthogonal feature', 'Secondary', 'Best 1D nonlinear + orthogonal structural novelty', data_preds['K']),
        'L': ('Random correction control', 'Negative Control', 'Matched mean, variance, and range random noise', data_preds['L']),
        'M': ('Shuffled correction control', 'Negative Control', 'Decoupled permutation of piecewise correction', data_preds['M']),
        'N': ('Permuted pairwise signal control', 'Negative Control', 'Shuffled input pairwise signal p', data_preds['N'])
    }

    ablation_records = []
    print(f"{'Code':<4} | {'Configuration':<38} | {'Category':<16} | {'Capital R²':<12} | {'Pearson r':<10} | {'SSE':<10} | {'ΔSSE vs S21':<12}")
    print("-" * 115)

    for code, (name, cat, desc, yp) in configs.items():
        yp = yp.astype(np.float64)
        sse = float(np.sum((y_true - yp) ** 2))
        r2 = 1.0 - (sse / SST)
        r = float(np.corrcoef(y_true, yp)[0, 1])
        r2_pearson = r ** 2
        mae = float(np.mean(np.abs(y_true - yp)))
        rmse = float(np.sqrt(np.mean((y_true - yp) ** 2)))
        d_sse = sse - sse_s21
        d_r2 = r2 - r2_s21

        ablation_records.append({
            "code": code,
            "name": name,
            "category": cat,
            "description": desc,
            "capital_r2": r2,
            "pearson_r": r,
            "pearson_r2": r2_pearson,
            "mae": mae,
            "rmse": rmse,
            "sse": sse,
            "delta_r2": d_r2,
            "delta_sse": d_sse
        })

        print(f"{code:<4} | {name:<38} | {cat:<16} | {r2:<12.6f} | {r:<10.4f} | {sse:<10.4f} | {d_sse:<+12.4f}")

    # Primary Stage 23 candidate (selected by OOF: Model D or H)
    with open("results/stage23/STAGE23_FROZEN_CONFIG.json", "r") as fp:
        f_cfg = json.load(fp)
    best_key = f_cfg['selected_oof_primary_model']

    key_to_code = {
        'linear_alpha_star': 'D',
        'linear_shrunk': 'E',
        'monotonic_spline': 'F',
        'isotonic': 'G',
        'piecewise_linear': 'H',
        'gam': 'I',
        'bilinear_2d': 'J',
        'piecewise_plus_orth': 'K'
    }
    cand_code = key_to_code.get(best_key, 'D')
    cand_row = [r for r in ablation_records if r['code'] == cand_code][0]
    y_cand_raw = configs[cand_code][3].astype(np.float32)

    # Apply Safety Gate
    gate = Stage23SafetyGate(sse_champ=sse_s21, r2_champ=r2_s21)
    gate_eval = gate.evaluate(y_true, y_cand_raw, y_s21_champ)

    print("\n" + "=" * 80)
    print("STAGE 23 BENCHMARK DECISION:")
    print(f"  Primary Candidate Code : Model {cand_code} ({cand_row['name']})")
    print(f"  Candidate Capital R²   : {cand_row['capital_r2']:.6f} (SSE = {cand_row['sse']:.4f})")
    print(f"  Working Champion S21   : {r2_s21:.6f} (SSE = {sse_s21:.4f})")
    print(f"  Net Delta vs S21       : ΔR² = {cand_row['delta_r2']:+.6f}, ΔSSE = {cand_row['delta_sse']:+.4f}")
    print(f"  Safety Gate Promoted   : {gate_eval['is_promoted']}")
    print(f"  Delivered Capital R²   : {gate_eval['r2_delivered']:.6f} (SSE = {gate_eval['sse_delivered']:.4f})")
    print("=" * 80)

    # Save benchmark results (exclude ndarray from json)
    gate_eval_json = {
        k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v))
        for k, v in gate_eval.items() if k != 'y_delivered'
    }

    benchmark_out = {
        "sst_frozen": SST,
        "n_mutations": N,
        "working_champion_s21": {
            "capital_r2": r2_s21,
            "sse": sse_s21,
            "pearson_r": float(np.corrcoef(y_true, y_s21_champ)[0, 1])
        },
        "raw_candidate": cand_row,
        "delivered_model": gate_eval_json,
        "ablation_records": ablation_records
    }

    with open("results/stage23/stage23_benchmark_results.json", "w") as fp:
        json.dump(benchmark_out, fp, indent=2)

    # Save Markdown Ablation Matrix
    md_lines = [
        "# Stage 23 Ablation Matrix (Configurations A–N)\n",
        f"Evaluated on frozen zero-shot benchmark (N=976, SST={SST:.4f}):\n",
        "| Code | Configuration | Category | Description | Capital R² | Pearson r | Pearson r² | MAE (kcal/mol) | RMSE (kcal/mol) | SSE | ΔR² vs S21 | ΔSSE vs S21 |",
        "| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    ]
    for r in ablation_records:
        md_lines.append(
            f"| **{r['code']}** | {r['name']} | {r['category']} | {r['description']} | **{r['capital_r2']:.6f}** | {r['pearson_r']:.4f} | {r['pearson_r2']:.4f} | {r['mae']:.4f} | {r['rmse']:.4f} | {r['sse']:.4f} | {r['delta_r2']:+.6f} | {r['delta_sse']:+.4f} |"
        )

    with open("results/stage23/STAGE23_ABLATION_MATRIX.md", "w") as fp:
        fp.write("\n".join(md_lines) + "\n")

    # Save final predictions array
    np.savez_compressed(
        "data/stage23/stage23_final_predictions.npz",
        y_true=y_true.astype(np.float32),
        y_champ_b=data_preds['A'].astype(np.float32),
        y_s21_champ=y_s21_champ.astype(np.float32),
        y_cand_raw=y_cand_raw,
        y_delivered=gate_eval['y_delivered'],
        p_bench=data_preds['p_bench']
    )

    print("\nBenchmark results and ablation matrix generated successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
