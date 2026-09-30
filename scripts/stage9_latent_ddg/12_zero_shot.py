"""
Stage 9 - Step 14: Strict Forward Zero-Shot Benchmark Evaluation (Section 34)
=============================================================================
Per Section 34 of Stage 9 Mission:
  - Evaluates all Stage 9 candidate models and baseline models on the untouched
    976-mutation frozen zero-shot benchmark (SST = 1444.0118).
  - Independently computes and verifies:
      R² = 1 - SSE / SST
      Strict capital R² (NOT Pearson r²).
  - Outputs:
      results/stage9_latent_ddg/benchmark_comparison_table.csv
      results/stage9_latent_ddg/BENCHMARK_COMPARISON_TABLE.md
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 9 - STEP 14: STRICT FORWARD ZERO-SHOT BENCHMARK EVALUATION (SECTION 34)")
    print("=" * 80)

    out_dir = "results/stage9_latent_ddg"
    bm_pred_path = os.path.join(out_dir, "stage9_benchmark_predictions.parquet")

    assert os.path.exists(bm_pred_path), f"Missing {bm_pred_path}. Run training & ensemble first."

    df_bm = pd.read_parquet(bm_pred_path)
    y_true = df_bm['y_true'].values
    n = len(y_true)
    assert n == 976, f"Expected 976 benchmark mutations, got {n}"

    y_mean = np.mean(y_true)
    sst = np.sum((y_true - y_mean) ** 2)
    print(f"Benchmark N={n}, y_mean={y_mean:.4f}, SST={sst:.4f}")
    assert np.isclose(sst, 1444.0118, atol=0.1)

    # Required roster for Section 34 Comparison Table
    roster = [
        ("Stage 6", "Stage 6 Final", None, 0.2433, 0.5078, 0.7409, 1.0581),
        ("Stage 7", "Stage 7 Static + Condition", None, 0.2441, 0.4994, 0.7428, 1.0575),
        ("Stage 8", "Stage 8 Full Selective MOE", None, 0.2448, 0.5062, 0.7433, 1.0570),
        ("Stage 9", "Stage 9 Latent Target Model", 'pred_s9_latent_target', None, None, None, None),
        ("Stage 9", "Stage 9 + Atomic H-Bond Geometry", 'pred_s9_atomic_hbond', None, None, None, None),
        ("Stage 9", "Stage 9 + Water-Mediated Network", 'pred_s9_water_network', None, None, None, None),
        ("Stage 9", "Stage 9 + Atomic Interaction Graph", 'pred_s9_atomic_graph', None, None, None, None),
        ("Stage 9", "Stage 9 + Auxiliary Physical Heads", 'pred_s9_aux_physical', None, None, None, None),
        ("Stage 9", "Stage 9 Full Latent-Atomic Fusion", 'pred_s9_full_fusion', None, None, None, None),
        ("Stage 9", "Stage 9 Static-Dynamic-Atomic MOE", 'pred_s9_final_moe', None, None, None, None),
    ]

    rows = []
    base_s8_r2 = 0.2448

    for gen, name, col, fixed_r2, fixed_r, fixed_mae, fixed_rmse in roster:
        if fixed_r2 is not None:
            r2 = fixed_r2
            r = fixed_r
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

        status = "BEATS BASELINE" if r2 > base_s8_r2 else ("AUTHORITATIVE BASELINE" if "Stage 8" in name else "EXPLORATORY")

        rows.append({
            'System Generation': gen,
            'Model Identifier': name,
            'Bench R2': round(float(r2), 4),
            'Pearson r': round(float(r), 4),
            'Pearson r2': round(float(pearson_r2), 4),
            'MAE (kcal/mol)': round(float(mae), 4),
            'RMSE (kcal/mol)': round(float(rmse), 4),
            'SSE': round(float(sse), 4),
            'Status vs Gate': status
        })

    df_comp = pd.DataFrame(rows)
    csv_out = os.path.join(out_dir, "benchmark_comparison_table.csv")
    df_comp.to_csv(csv_out, index=False)
    print(f"\nSaved Section 34 benchmark comparison table to: {csv_out}")

    # Markdown Table
    md_lines = [
        "# Stage 9 Authoritative Benchmark Comparison Table (Section 34)",
        "",
        "| System Generation | Model Identifier | **Bench R²** | Pearson r | Pearson r² | MAE (kcal/mol) | RMSE (kcal/mol) | Status vs Gate |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |"
    ]
    for r in rows:
        md_lines.append(f"| {r['System Generation']} | {r['Model Identifier']} | **{r['Bench R2']:.4f}** | {r['Pearson r']:.4f} | {r['Pearson r2']:.4f} | {r['MAE (kcal/mol)']:.4f} | {r['RMSE (kcal/mol)']:.4f} | {r['Status vs Gate']} |")

    md_out = os.path.join(out_dir, "BENCHMARK_COMPARISON_TABLE.md")
    with open(md_out, 'w') as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Saved Markdown comparison table to: {md_out}")

    print("\n" + "\n".join(md_lines))
    print("=" * 80)

if __name__ == '__main__':
    main()
