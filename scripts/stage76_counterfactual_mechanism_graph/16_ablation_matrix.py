"""
Stage 76 - Script 16: Systematic 16-Row Component Ablation Matrix
Evaluates all 16 component combinations specified in Prompt Section 21:
  1. Stage75 (Baseline)
  2. Stage75 + graph
  3. Stage75 + extreme transport
  4. Stage75 + meta-uncertainty
  5. Stage75 + residual boost
  6. graph + extreme
  7. graph + uncertainty
  8. extreme + uncertainty
  9. graph + boost
  10. extreme + boost
  11. uncertainty + boost
  12. graph + extreme + uncertainty
  13. graph + extreme + boost
  14. graph + uncertainty + boost
  15. extreme + uncertainty + boost
  16. FULL Stage76
For each configuration, reports:
  SSE, R^2, MAE, RMSE, Normal SSE, Moderate SSE, Strong SSE, Extreme SSE,
  Complex Wins/Losses/Ties vs Stage 75, Active Rate.
Outputs:
  results/stage76/STAGE76_ABLATION.csv
  results/stage76/stage76_ablation_summary.json
"""
import os
import json
import numpy as np
import pandas as pd

def compute_ablation_metrics(y_true, y_pred, y_base, complexes, sst):
    res = y_true - y_pred
    sse = float(np.sum(res**2))
    r2 = float(1.0 - sse / sst)
    mae = float(np.mean(np.abs(res)))
    rmse = float(np.sqrt(np.mean(res**2)))
    
    # Tail decomposition
    abs_e = np.abs(y_true - y_base)
    norm = abs_e < 1.0
    mod = (abs_e >= 1.0) & (abs_e < 2.0)
    strng = (abs_e >= 2.0) & (abs_e < 3.0)
    extr = abs_e >= 3.0
    
    sse_norm = float(np.sum(res[norm]**2))
    sse_mod = float(np.sum(res[mod]**2))
    sse_strng = float(np.sum(res[strng]**2))
    sse_extr = float(np.sum(res[extr]**2))
    
    # Complex-level wins/losses/ties vs y_base
    res_base = y_true - y_base
    wins, losses, ties = 0, 0, 0
    for c in np.unique(complexes):
        m = complexes == c
        sse_c_cand = np.sum(res[m]**2)
        sse_c_base = np.sum(res_base[m]**2)
        if sse_c_cand < sse_c_base - 1e-5:
            wins += 1
        elif sse_c_cand > sse_c_base + 1e-5:
            losses += 1
        else:
            ties += 1
            
    corr = y_pred - y_base
    active_rate = float(np.mean(np.abs(corr) > 1e-4) * 100)
    
    return {
        "sse": sse,
        "r2": r2,
        "mae": mae,
        "rmse": rmse,
        "normal_sse": sse_norm,
        "moderate_sse": sse_mod,
        "strong_sse": sse_strng,
        "extreme_sse": sse_extr,
        "complex_wins": wins,
        "complex_losses": losses,
        "complex_ties": ties,
        "active_rate_pct": active_rate
    }

def main():
    print("=== Stage 76 - Step 16: Systematic 16-Row Component Ablation Matrix ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Load Dev OOF predictions & components
    df_oof = pd.read_csv("results/stage76/STAGE76_OOF_PREDICTIONS.csv")
    y_true = df_oof['y_true'].values
    y_s75 = df_oof['y_stage75'].values
    y_s76 = df_oof['y_stage76'].values
    complexes = df_oof['complex_id'].values
    
    c_ext = pd.read_parquet("results/stage76/stage76_extreme_transport_dev.parquet")['c_extreme_gated'].values
    c_boost = pd.read_parquet("results/stage76/stage76_residual_boost_dev.parquet")['e_boost_pred'].values
    c_tensor = np.load("results/stage76/stage76_interaction_tensor.npz")['pred_tensor_dev']
    c_cont = np.load("results/stage76/stage76_contrastive_embedding.npz")['pred_dev']
    c_graph = 0.50 * c_tensor + 0.50 * c_cont
    
    conf = np.load("results/stage76/stage76_confidence_dev.npy")
    gamma_ood = np.load("results/stage76/stage76_ood_dev.npy")
    
    sst = float(np.sum((y_true - np.mean(y_true))**2))
    cap = 0.15
    
    # 2. Define the 16 Configurations
    # G = graph, E = extreme, U = uncertainty, B = boost
    def make_pred(use_g, use_e, use_u, use_b, is_full=False):
        if is_full:
            return y_s76
            
        components = []
        if use_g: components.append(0.20 * c_graph)
        if use_e: components.append(0.30 * c_ext)
        if use_b: components.append(0.50 * c_boost)
        
        if len(components) == 0:
            c = np.zeros(len(y_true))
        else:
            c = np.sum(components, axis=0)
            
        if use_u:
            c = c * conf * gamma_ood
            
        return y_s75 + np.clip(c, -cap, cap)

    configs = [
        ("Stage75", False, False, False, False, False),
        ("Stage75 + graph", True, False, False, False, False),
        ("Stage75 + extreme transport", False, True, False, False, False),
        ("Stage75 + meta-uncertainty", False, False, True, False, False),
        ("Stage75 + residual boost", False, False, False, True, False),
        ("graph + extreme", True, True, False, False, False),
        ("graph + uncertainty", True, False, True, False, False),
        ("extreme + uncertainty", False, True, True, False, False),
        ("graph + boost", True, False, False, True, False),
        ("extreme + boost", False, True, False, True, False),
        ("uncertainty + boost", False, False, True, True, False),
        ("graph + extreme + uncertainty", True, True, True, False, False),
        ("graph + extreme + boost", True, True, False, True, False),
        ("graph + uncertainty + boost", True, False, True, True, False),
        ("extreme + uncertainty + boost", False, True, True, True, False),
        ("FULL Stage76", True, True, True, True, True)
    ]
    
    ablation_rows = []
    print("\n  Evaluating 16-Row Ablation Matrix on Development Cohort:")
    print(f"  {'Configuration':<32} | {'SSE':>9} | {'R^2':>8} | {'MAE':>7} | {'dSSE':>8} | {'Wins':>4} | {'Loss':>4} | {'Act %':>5}")
    print("  " + "-"*92)
    
    base_sse = float(np.sum((y_true - y_s75)**2))
    for name, ug, ue, uu, ub, is_f in configs:
        y_p = make_pred(ug, ue, uu, ub, is_f)
        m = compute_ablation_metrics(y_true, y_p, y_s75, complexes, sst)
        m["configuration"] = name
        m["delta_sse_vs_s75"] = m["sse"] - base_sse
        ablation_rows.append(m)
        print(f"  {name:<32s} | {m['sse']:9.2f} | {m['r2']:8.4f} | {m['mae']:7.4f} | {m['delta_sse_vs_s75']:+8.2f} | {m['complex_wins']:4d} | {m['complex_losses']:4d} | {m['active_rate_pct']:5.1f}%")
        
    # 3. Save STAGE76_ABLATION.csv
    df_ablation = pd.DataFrame(ablation_rows)
    # Reorder columns
    cols = [
        "configuration", "sse", "delta_sse_vs_s75", "r2", "mae", "rmse",
        "normal_sse", "moderate_sse", "strong_sse", "extreme_sse",
        "complex_wins", "complex_losses", "complex_ties", "active_rate_pct"
    ]
    df_ablation = df_ablation[cols]
    out_csv = "results/stage76/STAGE76_ABLATION.csv"
    df_ablation.to_csv(out_csv, index=False)
    print(f"\n  Saved STAGE76_ABLATION.csv ({len(df_ablation)} configurations)")
    
    # 4. Save JSON summary
    out_json = "results/stage76/stage76_ablation_summary.json"
    with open(out_json, "w") as f:
        json.dump({
            "stage": 76,
            "ablation_results": ablation_rows
        }, f, indent=2)
    print(f"  Saved ablation summary to {out_json}")

if __name__ == "__main__":
    main()
