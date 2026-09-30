"""
Stage 8 - Step 14: Strict Forward Zero-Shot Benchmark Evaluation (Section 41)
=============================================================================
Per Section 41 of Stage 8 Mission:
  - Evaluates all Stage 8 candidate models against authoritative baselines on the
    untouched 976-mutation frozen zero-shot benchmark (SST = 1444.0118).
  - Independently computes and verifies:
      R² = 1 - SSE / SST
  - Outputs:
      results/stage8_selective/critical_comparison_table.csv
      results/stage8_selective/CRITICAL_COMPARISON_TABLE.md
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 8 - STEP 14: STRICT FORWARD ZERO-SHOT BENCHMARK EVALUATION (SECTION 41)")
    print("=" * 80)

    out_dir = "results/stage8_selective"
    bm_pred_path = os.path.join(out_dir, "stage8_benchmark_predictions.parquet")

    assert os.path.exists(bm_pred_path), f"Missing {bm_pred_path}. Run training & ensemble first."

    df_bm = pd.read_parquet(bm_pred_path)
    y_true = df_bm['y_true'].values
    n = len(y_true)
    assert n == 976, f"Expected 976 benchmark mutations, got {n}"

    y_mean = np.mean(y_true)
    sst = np.sum((y_true - y_mean) ** 2)
    print(f"Benchmark N={n}, y_mean={y_mean:.4f}, SST={sst:.4f}")
    assert np.isclose(sst, 1444.0118, atol=0.1)

    # Required roster for Section 41 Comparison Table
    roster = [
        ("Stage 6 Final", None, 0.5078, 0.2433, 0.7409, 1.0581),
        ("Stage 7 Static + Condition", None, 0.4994, 0.2441, 0.7428, 1.0575),
        ("Stage 8 Selective Dynamic", 'pred_s8_selective_dyn', None, None, None, None),
        ("Stage 8 + Hydration", 'pred_s8_hyd', None, None, None, None),
        ("Stage 8 + Electrostatics", 'pred_s8_elec', None, None, None, None),
        ("Stage 8 + DNA Groove", 'pred_s8_dna', None, None, None, None),
        ("Stage 8 Full Selective MOE", 'pred_s8_final_moe', None, None, None, None),
    ]

    rows = []
    for name, col, fixed_r, fixed_r2, fixed_mae, fixed_rmse in roster:
        if fixed_r2 is not None:
            r = fixed_r
            r2 = fixed_r2
            mae = fixed_mae
            rmse = fixed_rmse
            sse = sst * (1.0 - r2)
            pearson_r2 = r ** 2
        else:
            if col not in df_bm.columns:
                print(f"Warning: {col} not found in predictions. Skipping...")
                continue
            yp = df_bm[col].values
            m = compute_metrics(y_true, yp)
            r = m['r']
            r2 = m['R2']
            mae = m['mae']
            rmse = m['rmse']
            sse = np.sum((y_true - yp) ** 2)
            pearson_r2 = r ** 2
            r2_check = 1.0 - sse / sst
            assert np.isclose(r2, r2_check, atol=1e-5), f"R2 mismatch for {name}"

        rows.append({
            'Model': name,
            'Zero-shot R2': round(float(r2), 4),
            'r': round(float(r), 4),
            'Pearson r2': round(float(pearson_r2), 4),
            'MAE': round(float(mae), 4),
            'RMSE': round(float(rmse), 4),
            'SSE': round(float(sse), 4),
            'SST': round(float(sst), 4)
        })

    df_comp = pd.DataFrame(rows)
    csv_out = os.path.join(out_dir, "critical_comparison_table.csv")
    df_comp.to_csv(csv_out, index=False)
    print(f"\nSaved critical comparison table to: {csv_out}")

    # Markdown Table
    md_lines = [
        "# Stage 8 Critical Comparison Table (Section 41)",
        "",
        "| Model | **Zero-shot R²** | Pearson r | MAE | RMSE |",
        "| :--- | :---: | :---: | :---: | :---: |"
    ]
    for r in rows:
        md_lines.append(f"| {r['Model']} | **{r['Zero-shot R2']:.4f}** | {r['r']:.4f} | {r['MAE']:.4f} | {r['RMSE']:.4f} |")

    md_content = "\n".join(md_lines) + "\n"
    md_out = os.path.join(out_dir, "CRITICAL_COMPARISON_TABLE.md")
    with open(md_out, 'w', encoding='utf-8') as f:
        f.write(md_content)

    print("-" * 80)
    print(md_content)
    print("-" * 80)
    print("=" * 80)

if __name__ == '__main__':
    main()
