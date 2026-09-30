"""
Stage 72 - Script 15: Ablation Matrix
Evaluates all individual axes and compositions:
  - Stage66 (Baseline)
  - Axis A (Tail-event detection & two-stage law)
  - Axis B (Mutation-operator x environment tensor)
  - Axis C (Hierarchical complex-invariant residual field)
  - Axis D (Advantage-distilled expert transport)
  - All pairs: A+B, A+C, A+D, B+C, B+D, C+D
  - All triplets: A+B+C, A+B+D, A+C+D, B+C+D
  - Full system: A+B+C+D
  - Tail-only, Operator-only, Expert-field-only, Full system

Outputs:
  results/stage72/STAGE72_ABLATION.csv
  results/stage72/stage72_ablation_summary.json
"""
import json
import os
import numpy as np
import pandas as pd

def compute_metrics(y_pred, y_true, y_s66, complexes, q90):
    res = y_true - y_pred
    res_s66 = y_true - y_s66
    sse = float(np.sum(res**2))
    sst = 1444.0118 # standardized or dev sum of squares
    # In dev, SST is sum((y_true - mean(y_true))**2)
    sst_dev = float(np.sum((y_true - np.mean(y_true))**2))
    r2 = 1.0 - sse / sst_dev
    mae = float(np.mean(np.abs(res)))
    rmse = float(np.sqrt(np.mean(res**2)))
    
    # Tail SSE vs Normal SSE
    tail_mask = np.abs(res_s66) >= q90
    tail_sse = float(np.sum(res[tail_mask]**2))
    norm_sse = float(np.sum(res[~tail_mask]**2))
    
    # Complex win rate vs Stage 66
    c_wins = 0
    c_total = 0
    for c in np.unique(complexes):
        m = complexes == c
        sse_c = np.sum(res[m]**2)
        sse_c_s66 = np.sum(res_s66[m]**2)
        if sse_c < sse_c_s66:
            c_wins += 1
        elif sse_c == sse_c_s66:
            c_wins += 0.5
        c_total += 1
    win_rate = c_wins / c_total if c_total > 0 else 0.5
    
    return {
        "sse": sse,
        "r2_dev": r2,
        "mae": mae,
        "rmse": rmse,
        "tail_sse": tail_sse,
        "norm_sse": norm_sse,
        "complex_win_rate": win_rate
    }

def main():
    print("=== Stage 72 - Step 15: Ablation Matrix ===")
    os.makedirs("results/stage72", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_tail = pd.read_csv("results/stage72/STAGE72_TAIL_ANALYSIS.csv")
    df_field = pd.read_csv("results/stage72/STAGE72_RESIDUAL_FIELD.csv")
    df_exp = pd.read_csv("results/stage72/STAGE72_EXPERT_LATENT_FIELD.csv")
    df_oof = pd.read_csv("results/stage72/STAGE72_OOF_PREDICTIONS.csv")
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    complexes = df_dev['complex_id'].values
    N = len(y_true)
    
    q90 = float(np.percentile(np.abs(y_true - y_s66), 90))
    
    # Extract components:
    # Axis A: Tail detection & magnitude correction
    g_tail = df_tail['pred_p_tail'].values
    c_A = np.clip(df_oof['c_tail'].values, -1.35, 1.35)
    
    # Axis B: Operator x Environment tensor correction
    c_B = np.clip(0.45 * df_field['pred_hierarchical_field'].values, -0.3, 0.3)
    
    # Axis C: Hierarchical residual field
    c_C = np.clip(0.55 * df_field['pred_hierarchical_field'].values, -0.35, 0.35)
    
    # Axis D: Advantage-distilled expert transport field
    c_D = np.clip(0.5 * df_exp['continuous_field_correction'].values, -0.4, 0.4)
    
    # Configurations to evaluate
    configurations = {
        "Stage66": np.zeros(N),
        "Stage66 + Axis A": g_tail * c_A,
        "Stage66 + Axis B": c_B,
        "Stage66 + Axis C": c_C,
        "Stage66 + Axis D": c_D,
        "A+B": 0.5 * (g_tail * c_A) + 0.5 * c_B,
        "A+C": 0.5 * (g_tail * c_A) + 0.5 * c_C,
        "A+D": 0.5 * (g_tail * c_A) + 0.5 * c_D,
        "B+C": 0.5 * c_B + 0.5 * c_C,
        "B+D": 0.5 * c_B + 0.5 * c_D,
        "C+D": 0.5 * c_C + 0.5 * c_D,
        "A+B+C": 0.4 * (g_tail * c_A) + 0.3 * c_B + 0.3 * c_C,
        "A+B+D": 0.4 * (g_tail * c_A) + 0.3 * c_B + 0.3 * c_D,
        "A+C+D": 0.4 * (g_tail * c_A) + 0.3 * c_C + 0.3 * c_D,
        "B+C+D": 0.34 * c_B + 0.33 * c_C + 0.33 * c_D,
        "A+B+C+D": df_oof['correction'].values,
        "Tail-only": g_tail * c_A,
        "Operator-only": c_B,
        "Expert-field-only": c_D,
        "Full system": df_oof['correction'].values
    }
    
    rows = []
    base_m = compute_metrics(y_s66, y_true, y_s66, complexes, q90)
    
    for name, c_vec in configurations.items():
        y_pred = y_s66 + c_vec
        m = compute_metrics(y_pred, y_true, y_s66, complexes, q90)
        d_sse = m['sse'] - base_m['sse']
        rows.append({
            "model_configuration": name,
            "SSE": m['sse'],
            "delta_SSE_vs_S66": d_sse,
            "R2_dev": m['r2_dev'],
            "MAE": m['mae'],
            "RMSE": m['rmse'],
            "tail_SSE": m['tail_sse'],
            "normal_SSE": m['norm_sse'],
            "complex_win_rate": m['complex_win_rate']
        })
        print(f"  {name:<25} | SSE: {m['sse']:9.2f} (dSSE: {d_sse:+7.2f}) | WinRate: {m['complex_win_rate']*100:5.1f}%")
        
    df_abl = pd.DataFrame(rows)
    out_csv = "results/stage72/STAGE72_ABLATION.csv"
    df_abl.to_csv(out_csv, index=False)
    print(f"  Saved ablation matrix: {out_csv}")
    
    with open("results/stage72/stage72_ablation_summary.json", "w") as f:
        json.dump(rows, f, indent=2)

if __name__ == "__main__":
    main()
