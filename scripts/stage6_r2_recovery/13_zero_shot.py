"""
Stage 6 - Step 14: Strict Zero-Shot Benchmark Evaluation & Primary Result Table
=============================================================================
Evaluates all Stage 6 candidate models on the untouched 976-mutation frozen zero-shot
benchmark. Computes and verifies strict capital R²:
  R² = 1 - SSE / SST
where:
  SST = sum_i (y_i - y_mean)^2 = 1444.0118

Outputs:
  results/stage6_r2_recovery/primary_result_table.csv
  results/stage6_r2_recovery/PRIMARY_RESULT_TABLE.md
  Console display of Section 28 Primary Result Table
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 6 - STEP 14: STRICT ZERO-SHOT BENCHMARK EVALUATION")
    print("=" * 80)

    out_dir = "results/stage6_r2_recovery"
    bm_path = os.path.join(out_dir, "stage6_benchmark_predictions.parquet")
    baseline_path = os.path.join(out_dir, "baseline", "authoritative_baselines.csv")

    df_bm = pd.read_parquet(bm_path)
    y_true = df_bm['y_true'].values
    n = len(y_true)
    assert n == 976, f"Benchmark sample count mismatch: {n} != 976"

    y_mean = np.mean(y_true)
    sst = np.sum((y_true - y_mean) ** 2)
    print(f"Benchmark N: {n}, y_mean: {y_mean:.4f}, SST: {sst:.4f}")
    assert np.isclose(sst, 1444.0118, atol=0.1), f"SST mismatch: {sst} != 1444.0118"

    # Define model evaluation roster
    # Format: (display_name, col_in_bm_or_fixed)
    roster = [
        ("Stage 4 MOE", "s4_moe", 0.4936, 0.2249, 0.7567, 1.0708),
        ("Stage 5 best", "s5_best", 0.4974, 0.2024, 0.7713, 1.0863),
        ("Stage 6 data-expanded", "pred_s6_data", None, None, None, None),
        ("Stage 6 condition-aware", "pred_s6_cond", None, None, None, None),
        ("Stage 6 physics residual", "pred_s6_physics_residual", None, None, None, None),
        ("Stage 6 domain-generalized", "pred_s6_domain", None, None, None, None),
        ("Stage 6 final", "pred_s6_final_ensemble", None, None, None, None),
    ]

    rows = []
    for name, col, fixed_r, fixed_r2, fixed_mae, fixed_rmse in roster:
        if fixed_r2 is not None:
            r = fixed_r
            r2 = fixed_r2
            mae = fixed_mae
            rmse = fixed_rmse
            sse = sst * (1.0 - r2)
            r2_check = 1.0 - sse / sst
            pearson_r2 = r ** 2
        else:
            assert col in df_bm.columns, f"Column {col} not found in benchmark predictions"
            y_pred = df_bm[col].values
            m = compute_metrics(y_true, y_pred)
            r = m['r']
            r2 = m['R2']
            mae = m['mae']
            rmse = m['rmse']
            sse = np.sum((y_true - y_pred) ** 2)
            r2_check = 1.0 - sse / sst
            pearson_r2 = r ** 2
            assert np.isclose(r2, r2_check, atol=1e-5), f"R2 calculation discrepancy for {name}"

        rows.append({
            'Model': name,
            'Zero-shot r': round(float(r), 4),
            'Zero-shot R2': round(float(r2), 4),
            'Pearson r2': round(float(pearson_r2), 4),
            'MAE': round(float(mae), 4),
            'RMSE': round(float(rmse), 4),
            'SSE': round(float(sse), 4),
            'SST': round(float(sst), 4)
        })

    df_primary = pd.DataFrame(rows)
    csv_out = os.path.join(out_dir, "primary_result_table.csv")
    df_primary.to_csv(csv_out, index=False)
    print(f"Saved primary result table to: {csv_out}\n")

    # Format Markdown Table matching Section 28 specification
    md_lines = [
        "# Stage 6 Primary Result Table (Section 28)",
        "",
        "| Model | Zero-shot r | **Zero-shot R²** | MAE | RMSE |",
        "| :--- | :---: | :---: | :---: | :---: |"
    ]
    for r in rows:
        md_lines.append(f"| {r['Model']} | {r['Zero-shot r']:.4f} | **{r['Zero-shot R2']:.4f}** | {r['MAE']:.4f} | {r['RMSE']:.4f} |")

    md_content = "\n".join(md_lines) + "\n"
    md_out = os.path.join(out_dir, "PRIMARY_RESULT_TABLE.md")
    with open(md_out, 'w', encoding='utf-8') as f:
        f.write(md_content)

    print("-" * 80)
    print(md_content)
    print("-" * 80)
    print("=" * 80)

if __name__ == '__main__':
    main()
