"""
Stage 76 - Script 20: Single Frozen Official Benchmark Evaluation
Evaluates the frozen Stage 76 system strictly ONCE on the official benchmark:
  N = 976 mutations
  93 unseen PDB complexes
  SST = 1444.0118
Calculates:
  - Final SSE, Capital R^2 (1 - SSE / 1444.0118), MAE, RMSE, Pearson r
  - Delta SSE & Delta R^2 vs Stage 75 (champion anchor), Stage 73, Stage 66
  - 93-complex wins/losses/ties
  - Tail decomposition (Normal, Moderate, Strong, Extreme)
Outputs:
  results/stage76/STAGE76_PREDICTIONS.csv
  results/stage76/STAGE76_RESULT.json
  results/stage76/STAGE76_RESULT.txt
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 76 - Step 20: Official Benchmark Evaluation (Frozen) ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Load Baseline Predictions
    df_s75 = pd.read_csv("results/stage75/STAGE75_PREDICTIONS.csv")
    assert len(df_s75) == 976, f"Expected 976 benchmark rows, got {len(df_s75)}"
    n_complexes = df_s75['complex_id'].nunique()
    assert n_complexes == 93, f"Expected 93 unseen complexes, got {n_complexes}"
    
    y_true = df_s75['y_true'].values
    y_s75 = df_s75['y_stage75'].values
    y_s73 = df_s75['y_stage73'].values
    y_s66 = df_s75['y_stage66'].values
    complexes = df_s75['complex_id'].values
    
    # 2. Load Frozen Stage 76 Benchmark Correction
    c76_bm = np.load("results/stage76/stage76_c76_bench.npy")
    assert len(c76_bm) == 976, f"Expected 976 corrections, got {len(c76_bm)}"
    
    # Load auxiliary data for predictions CSV
    conf_bm = np.load("results/stage76/stage76_confidence_bench.npy")
    g_bott_bm = pd.read_parquet("results/stage76/stage76_graph_bottleneck_bench.parquet")
    mech_bm = pd.read_csv("results/stage76/STAGE76_MECHANISM_POSTERIORS.csv")
    
    # 3. Final Prediction
    y_s76 = y_s75 + c76_bm
    
    # 4. Metric Calculations
    sst = 1444.0118
    res_s76 = y_true - y_s76
    res_s75 = y_true - y_s75
    res_s73 = y_true - y_s73
    res_s66 = y_true - y_s66
    
    sse_s76 = float(np.sum(res_s76**2))
    r2_s76 = float(1.0 - sse_s76 / sst)
    mae_s76 = float(np.mean(np.abs(res_s76)))
    rmse_s76 = float(np.sqrt(np.mean(res_s76**2)))
    r_s76 = float(np.corrcoef(y_true, y_s76)[0, 1])
    
    sse_s75 = float(np.sum(res_s75**2))
    r2_s75 = float(1.0 - sse_s75 / sst)
    mae_s75 = float(np.mean(np.abs(res_s75)))
    rmse_s75 = float(np.sqrt(np.mean(res_s75**2)))
    r_s75 = float(np.corrcoef(y_true, y_s75)[0, 1])
    
    sse_s73 = float(np.sum(res_s73**2))
    r2_s73 = float(1.0 - sse_s73 / sst)
    mae_s73 = float(np.mean(np.abs(res_s73)))
    rmse_s73 = float(np.sqrt(np.mean(res_s73**2)))
    r_s73 = float(np.corrcoef(y_true, y_s73)[0, 1])
    
    sse_s66 = float(np.sum(res_s66**2))
    r2_s66 = float(1.0 - sse_s66 / sst)
    mae_s66 = float(np.mean(np.abs(res_s66)))
    rmse_s66 = float(np.sqrt(np.mean(res_s66**2)))
    r_s66 = float(np.corrcoef(y_true, y_s66)[0, 1])
    
    # Deltas
    dsse_vs_s75 = sse_s76 - sse_s75
    dr2_vs_s75 = r2_s76 - r2_s75
    dsse_vs_s73 = sse_s76 - sse_s73
    dr2_vs_s73 = r2_s76 - r2_s73
    dsse_vs_s66 = sse_s76 - sse_s66
    dr2_vs_s66 = r2_s76 - r2_s66
    
    # 5. Complex-level Wins/Losses/Ties vs Stage 75
    wins_s75, losses_s75, ties_s75 = 0, 0, 0
    wins_s73, losses_s73, ties_s73 = 0, 0, 0
    wins_s66, losses_s66, ties_s66 = 0, 0, 0
    
    for c in np.unique(complexes):
        m = complexes == c
        sse_c_76 = np.sum(res_s76[m]**2)
        sse_c_75 = np.sum(res_s75[m]**2)
        sse_c_73 = np.sum(res_s73[m]**2)
        sse_c_66 = np.sum(res_s66[m]**2)
        
        if sse_c_76 < sse_c_75 - 1e-5: wins_s75 += 1
        elif sse_c_76 > sse_c_75 + 1e-5: losses_s75 += 1
        else: ties_s75 += 1
        
        if sse_c_76 < sse_c_73 - 1e-5: wins_s73 += 1
        elif sse_c_76 > sse_c_73 + 1e-5: losses_s73 += 1
        else: ties_s73 += 1
        
        if sse_c_76 < sse_c_66 - 1e-5: wins_s66 += 1
        elif sse_c_76 > sse_c_66 + 1e-5: losses_s66 += 1
        else: ties_s66 += 1
        
    # 6. Tail Decomposition (based on |e75| to monitor preservation & tail recovery)
    abs_e75 = np.abs(res_s75)
    norm_mask = abs_e75 < 1.0
    mod_mask = (abs_e75 >= 1.0) & (abs_e75 < 2.0)
    strng_mask = (abs_e75 >= 2.0) & (abs_e75 < 3.0)
    extr_mask = abs_e75 >= 3.0
    
    norm_sse_75 = float(np.sum(res_s75[norm_mask]**2))
    norm_sse_76 = float(np.sum(res_s76[norm_mask]**2))
    
    mod_sse_75 = float(np.sum(res_s75[mod_mask]**2))
    mod_sse_76 = float(np.sum(res_s76[mod_mask]**2))
    
    strng_sse_75 = float(np.sum(res_s75[strng_mask]**2))
    strng_sse_76 = float(np.sum(res_s76[strng_mask]**2))
    
    extr_sse_75 = float(np.sum(res_s75[extr_mask]**2))
    extr_sse_76 = float(np.sum(res_s76[extr_mask]**2))
    
    act_rate = float(np.mean(np.abs(c76_bm) > 1e-4) * 100)
    
    # 7. Print Comprehensive Official Results
    print("\n" + "="*80)
    print("STAGE 76 OFFICIAL BENCHMARK EVALUATION RESULTS")
    print("="*80)
    print(f"  Benchmark Size:       N = 976, Complexes = 93")
    print(f"  Benchmark SST:        {sst:.4f}")
    print(f"  Stage 66 SSE:         {sse_s66:.4f} (R² = {r2_s66:.6f}, MAE = {mae_s66:.4f}, RMSE = {rmse_s66:.4f}, r = {r_s66:.4f})")
    print(f"  Stage 73 SSE:         {sse_s73:.4f} (R² = {r2_s73:.6f}, MAE = {mae_s73:.4f}, RMSE = {rmse_s73:.4f}, r = {r_s73:.4f})")
    print(f"  Stage 75 SSE (Anchor):{sse_s75:.4f} (R² = {r2_s75:.6f}, MAE = {mae_s75:.4f}, RMSE = {rmse_s75:.4f}, r = {r_s75:.4f})")
    print(f"  Stage 76 SSE:         {sse_s76:.4f} (R² = {r2_s76:.6f}, MAE = {mae_s76:.4f}, RMSE = {rmse_s76:.4f}, r = {r_s76:.4f})")
    print("-" * 80)
    print(f"  Delta SSE vs Stage 75: {dsse_vs_s75:+.4f} (Delta R²: {dr2_vs_s75:+.6f})")
    print(f"  Delta SSE vs Stage 73: {dsse_vs_s73:+.4f} (Delta R²: {dr2_vs_s73:+.6f})")
    print(f"  Delta SSE vs Stage 66: {dsse_vs_s66:+.4f} (Delta R²: {dr2_vs_s66:+.6f})")
    print(f"  93-Complex Record vs S75: {wins_s75} Wins / {losses_s75} Losses / {ties_s75} Ties (Net: {wins_s75 - losses_s75:+d})")
    print(f"  93-Complex Record vs S73: {wins_s73} Wins / {losses_s73} Losses / {ties_s73} Ties (Net: {wins_s73 - losses_s73:+d})")
    print(f"  Active Corrections:   {act_rate:.1f}%")
    print("-" * 80)
    print(f"  Normal Tier (|e|<1):    SSE {norm_sse_75:.2f} -> {norm_sse_76:.2f} (dSSE: {norm_sse_76 - norm_sse_75:+.4f})")
    print(f"  Moderate Tail (1<=|e|<2): SSE {mod_sse_75:.2f} -> {mod_sse_76:.2f} (dSSE: {mod_sse_76 - mod_sse_75:+.4f})")
    print(f"  Strong Tail (2<=|e|<3):   SSE {strng_sse_75:.2f} -> {strng_sse_76:.2f} (dSSE: {strng_sse_76 - strng_sse_75:+.4f})")
    print(f"  Extreme Tail (|e|>=3):    SSE {extr_sse_75:.2f} -> {extr_sse_76:.2f} (dSSE: {extr_sse_76 - extr_sse_75:+.4f})")
    print("=" * 80)
    
    # 8. Save STAGE76_PREDICTIONS.csv
    df_pred_out = pd.DataFrame({
        "mutation_id": df_s75['mutation_id'].values,
        "complex_id": df_s75['complex_id'].values,
        "wild_type": df_s75['wild_type'].values,
        "mutant": df_s75['mutant'].values,
        "y_true": y_true,
        "y_stage66": y_s66,
        "y_stage73": y_s73,
        "y_stage75": y_s75,
        "y_stage76": y_s76,
        "correction_76": c76_bm,
        "residual_s75": res_s75,
        "residual_s76": res_s76,
        "unified_confidence": conf_bm,
        "composite_bottleneck": g_bott_bm['composite_bottleneck'].values,
        "primary_mechanism": mech_bm['primary_mechanism'].values,
        "is_transported": (np.abs(c76_bm) > 1e-4).astype(int)
    })
    pred_csv = "results/stage76/STAGE76_PREDICTIONS.csv"
    df_pred_out.to_csv(pred_csv, index=False)
    print(f"\n  Saved STAGE76_PREDICTIONS.csv ({len(df_pred_out)} rows)")
    
    # 9. Save STAGE76_RESULT.json
    res_dict = {
        "stage": 76,
        "system_name": "Stage 76 Counterfactual Mechanism Graph + Extreme-Tail Causal Transport + Meta-Uncertainty Calibration + Stage 75 Residual Boost",
        "benchmark_evaluation": {
            "n_samples": 976,
            "n_complexes": 93,
            "sst": sst,
            "stage66_sse": sse_s66,
            "stage66_r2": r2_s66,
            "stage66_mae": mae_s66,
            "stage66_rmse": rmse_s66,
            "stage66_pearson_r": r_s66,
            "stage73_sse": sse_s73,
            "stage73_r2": r2_s73,
            "stage73_mae": mae_s73,
            "stage73_rmse": rmse_s73,
            "stage73_pearson_r": r_s73,
            "stage75_sse": sse_s75,
            "stage75_r2": r2_s75,
            "stage75_mae": mae_s75,
            "stage75_rmse": rmse_s75,
            "stage75_pearson_r": r_s75,
            "stage76_sse": sse_s76,
            "stage76_r2": r2_s76,
            "stage76_mae": mae_s76,
            "stage76_rmse": rmse_s76,
            "stage76_pearson_r": r_s76,
            "delta_sse_vs_stage75": dsse_vs_s75,
            "delta_r2_vs_stage75": dr2_vs_s75,
            "delta_sse_vs_stage73": dsse_vs_s73,
            "delta_r2_vs_stage73": dr2_vs_s73,
            "delta_sse_vs_stage66": dsse_vs_s66,
            "delta_r2_vs_stage66": dr2_vs_s66,
            "complex_wins_vs_s75": wins_s75,
            "complex_losses_vs_s75": losses_s75,
            "complex_ties_vs_s75": ties_s75,
            "net_complex_wins_vs_s75": wins_s75 - losses_s75,
            "complex_wins_vs_s73": wins_s73,
            "complex_losses_vs_s73": losses_s73,
            "complex_ties_vs_s73": ties_s73,
            "net_complex_wins_vs_s73": wins_s73 - losses_s73,
            "normal_tier_sse_s75": norm_sse_75,
            "normal_tier_sse_s76": norm_sse_76,
            "delta_normal_sse": norm_sse_76 - norm_sse_75,
            "moderate_tail_sse_s75": mod_sse_75,
            "moderate_tail_sse_s76": mod_sse_76,
            "delta_moderate_tail_sse": mod_sse_76 - mod_sse_75,
            "strong_tail_sse_s75": strng_sse_75,
            "strong_tail_sse_s76": strng_sse_76,
            "delta_strong_tail_sse": strng_sse_76 - strng_sse_75,
            "extreme_tail_sse_s75": extr_sse_75,
            "extreme_tail_sse_s76": extr_sse_76,
            "delta_extreme_tail_sse": extr_sse_76 - extr_sse_75,
            "active_transport_rate_pct": act_rate,
            "target_maximum_sse": 866.4071,
            "target_capital_r2": 0.400000,
            "target_achieved": bool(r2_s76 >= 0.400000),
            "beats_stage75": bool(sse_s76 < sse_s75),
            "beats_stage73": bool(sse_s76 < sse_s73),
            "beats_stage66": bool(sse_s76 < sse_s66)
        }
    }
    
    out_json = "results/stage76/STAGE76_RESULT.json"
    with open(out_json, "w") as f:
        json.dump(res_dict, f, indent=2)
    print(f"  Saved STAGE76_RESULT.json")
    
    # 10. Save STAGE76_RESULT.txt
    txt_content = f"""STAGE 76 BENCHMARK EVALUATION SUMMARY
==========================================
Samples: 976 (93 unseen complexes)
SST:     {sst:.4f}

Stage 66 SSE: {sse_s66:.4f} | R2: {r2_s66:.6f}
Stage 73 SSE: {sse_s73:.4f} | R2: {r2_s73:.6f}
Stage 75 SSE: {sse_s75:.4f} | R2: {r2_s75:.6f} (Anchor)
Stage 76 SSE: {sse_s76:.4f} | R2: {r2_s76:.6f} (Champion Candidate)

MAE:          {mae_s76:.4f} (vs S75: {mae_s75:.4f})
RMSE:         {rmse_s76:.4f} (vs S75: {rmse_s75:.4f})
Pearson r:    {r_s76:.4f} (vs S75: {r_s75:.4f})

Delta SSE vs Stage 75: {dsse_vs_s75:+.4f}
Delta R2 vs Stage 75:  {dr2_vs_s75:+.6f}
Delta SSE vs Stage 73: {dsse_vs_s73:+.4f}
Delta SSE vs Stage 66: {dsse_vs_s66:+.4f}

93-Complex Record vs Stage 75: {wins_s75}W / {losses_s75}L / {ties_s75}T (Net: {wins_s75 - losses_s75:+d})
93-Complex Record vs Stage 73: {wins_s73}W / {losses_s73}L / {ties_s73}T (Net: {wins_s73 - losses_s73:+d})

Tail Breakdown vs Stage 75:
- Normal (|e|<1):      {norm_sse_75:.2f} -> {norm_sse_76:.2f} ({norm_sse_76 - norm_sse_75:+.4f})
- Moderate (1<=|e|<2): {mod_sse_75:.2f} -> {mod_sse_76:.2f} ({mod_sse_76 - mod_sse_75:+.4f})
- Strong (2<=|e|<3):   {strng_sse_75:.2f} -> {strng_sse_76:.2f} ({strng_sse_76 - strng_sse_75:+.4f})
- Extreme (|e|>=3):    {extr_sse_75:.2f} -> {extr_sse_76:.2f} ({extr_sse_76 - extr_sse_75:+.4f})
==========================================
"""
    out_txt = "results/stage76/STAGE76_RESULT.txt"
    with open(out_txt, "w") as f:
        f.write(txt_content)
    print(f"  Saved STAGE76_RESULT.txt")

if __name__ == "__main__":
    main()
