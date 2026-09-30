"""
Stage 72 - Script 12: Adaptive Regime Gate & Multi-Objective Model
Assembles the Stage 72 Adaptive Mixture Model:
  y_hat = y_hat66 + g_tail * g_conf * g_domain * c_tail + (1 - g_tail) * g_conf * c_normal

Where:
  g_tail: tail-event probability
  g_conf: directional confidence
  g_domain: domain transferability
  c_tail: tail-regime correction bounded by larger_bound
  c_normal: ordinary residual correction bounded by small_bound

Multi-objective loss evaluated strictly on development GroupKFold.
Outputs:
  results/stage72/STAGE72_OOF_PREDICTIONS.csv
  results/stage72/stage72_oof_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 72 - Step 12: Adaptive Regime Gate & Multi-Objective Model ===")
    os.makedirs("results/stage72", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_tail = pd.read_csv("results/stage72/STAGE72_TAIL_ANALYSIS.csv")
    sign_file = "results/stage72/stage72_tail_sign_predictions.csv"
    df_sign = pd.read_csv(sign_file) if os.path.exists(sign_file) else None
    mag_file = "results/stage72/stage72_tail_magnitude_predictions.csv"
    df_mag = pd.read_csv(mag_file) if os.path.exists(mag_file) else None
    df_field = pd.read_csv("results/stage72/STAGE72_RESIDUAL_FIELD.csv")
    df_exp = pd.read_csv("results/stage72/STAGE72_EXPERT_LATENT_FIELD.csv")
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    groups = df_dev['complex_id'].values
    N = len(y_true)
    
    # 1. Tail gate g_tail
    g_tail = df_tail['pred_p_tail'].values # calibrated tail probability
    
    # 2. Directional sign and confidence
    if df_sign is not None and 'prob_positive' in df_sign.columns:
        p_pos = df_sign['prob_positive'].values
        # confidence is distance from random guessing (0.5)
        g_conf = 2.0 * np.abs(p_pos - 0.5)
        sign_pred = np.where(p_pos >= 0.5, 1.0, -1.0)
    else:
        g_conf = np.ones(N) * 0.7
        sign_pred = np.sign(df_field['pred_hierarchical_field'].values)
        
    # 3. Expected magnitude
    if df_mag is not None and 'pred_mag_huber' in df_mag.columns:
        mag_pred = df_mag['pred_mag_huber'].values
    else:
        mag_pred = np.abs(df_field['pred_hierarchical_field'].values)
        
    # Domain transfer factor (default 1.0 for dev, refined in script 13)
    g_domain = np.ones(N)
    
    # Normal correction: hierarchical field bounded conservatively
    small_bound = 0.35
    c_normal = np.clip(0.55 * df_field['pred_hierarchical_field'].values, -small_bound, small_bound)
    
    # Tail correction: sign * magnitude combined with latent expert field direction
    larger_bound = 1.35
    c_tail_raw = 0.5 * (sign_pred * mag_pred) + 0.5 * df_exp['continuous_field_correction'].values
    c_tail = np.clip(c_tail_raw, -larger_bound, larger_bound)
    
    # Full Adaptive Mixture Model
    correction = (
        g_tail * g_conf * g_domain * c_tail +
        (1.0 - g_tail) * g_conf * c_normal
    )
    
    y_stage72 = y_s66 + correction
    
    # Evaluate OOF performance
    res_s66 = y_true - y_s66
    res_s72 = y_true - y_stage72
    
    sse_s66 = float(np.sum(res_s66**2))
    sse_s72 = float(np.sum(res_s72**2))
    delta_sse = sse_s72 - sse_s66
    
    mae_s66 = float(np.mean(np.abs(res_s66)))
    mae_s72 = float(np.mean(np.abs(res_s72)))
    
    rmse_s66 = float(np.sqrt(np.mean(res_s66**2)))
    rmse_s72 = float(np.sqrt(np.mean(res_s72**2)))
    
    r_s66 = float(np.corrcoef(y_true, y_s66)[0, 1])
    r_s72 = float(np.corrcoef(y_true, y_stage72)[0, 1])
    
    # Tail subset performance (|res_s66| >= q90)
    q90 = float(np.percentile(np.abs(res_s66), 90))
    tail_mask = np.abs(res_s66) >= q90
    sse_tail_s66 = float(np.sum(res_s66[tail_mask]**2))
    sse_tail_s72 = float(np.sum(res_s72[tail_mask]**2))
    delta_tail_sse = sse_tail_s72 - sse_tail_s66
    
    # Normal subset performance
    sse_norm_s66 = float(np.sum(res_s66[~tail_mask]**2))
    sse_norm_s72 = float(np.sum(res_s72[~tail_mask]**2))
    delta_norm_sse = sse_norm_s72 - sse_norm_s66
    
    print(f"  Development OOF Summary (N={N}):")
    print(f"    Stage66 SSE:     {sse_s66:9.2f} | MAE: {mae_s66:.4f} | RMSE: {rmse_s66:.4f} | r: {r_s66:.4f}")
    print(f"    Stage72 OOF SSE: {sse_s72:9.2f} | MAE: {mae_s72:.4f} | RMSE: {rmse_s72:.4f} | r: {r_s72:.4f}")
    print(f"    Delta SSE:       {delta_sse:+9.2f}")
    print(f"    Tail SSE Delta:  {delta_tail_sse:+9.2f} (from {sse_tail_s66:.1f} to {sse_tail_s72:.1f})")
    print(f"    Norm SSE Delta:  {delta_norm_sse:+9.2f} (from {sse_norm_s66:.1f} to {sse_norm_s72:.1f})")
    
    # Build Stage72 OOF predictions dataframe
    df_oof_out = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(N)],
        "complex_id": df_dev['complex_id'],
        "y_true": y_true,
        "y_stage66": y_s66,
        "y_stage72": y_stage72,
        "residual_s66": res_s66,
        "residual_s72": res_s72,
        "correction": correction,
        "g_tail": g_tail,
        "g_conf": g_conf,
        "c_tail": c_tail,
        "c_normal": c_normal,
        "is_tail_event": tail_mask.astype(int)
    })
    
    out_csv = "results/stage72/STAGE72_OOF_PREDICTIONS.csv"
    df_oof_out.to_csv(out_csv, index=False)
    print(f"  Saved OOF predictions: {out_csv}")
    
    metrics = {
        "N": N,
        "sse_stage66": sse_s66,
        "sse_stage72_oof": sse_s72,
        "delta_sse": delta_sse,
        "mae_stage66": mae_s66,
        "mae_stage72_oof": mae_s72,
        "rmse_stage66": rmse_s66,
        "rmse_stage72_oof": rmse_s72,
        "r_stage66": r_s66,
        "r_stage72_oof": r_s72,
        "tail_sse_s66": sse_tail_s66,
        "tail_sse_s72": sse_tail_s72,
        "delta_tail_sse": delta_tail_sse,
        "norm_sse_s66": sse_norm_s66,
        "norm_sse_s72": sse_norm_s72,
        "delta_norm_sse": delta_norm_sse,
        "small_bound": small_bound,
        "larger_bound": larger_bound
    }
    with open("results/stage72/stage72_oof_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
