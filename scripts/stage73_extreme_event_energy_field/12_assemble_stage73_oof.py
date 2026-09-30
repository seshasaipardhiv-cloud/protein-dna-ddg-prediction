"""
Stage 73 - Script 12: Assembly of Development OOF Predictions
Assembles the complete Stage 73 selective transport model on development data:
  - Axis A: Conditional tail distribution & multi-quantiles
  - Axis B: Physical energy field & displacement manifold
  - Axis C: Expert copula latent coordinates
  - Axis D: Conformal risk-gated selective transport
Outputs:
  results/stage73/STAGE73_OOF_PREDICTIONS.csv
  results/stage73/stage73_oof_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 73 - Step 12: Assemble Stage 73 OOF Predictions ===")
    os.makedirs("results/stage73", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_dist = pd.read_csv("results/stage73/STAGE73_RESIDUAL_DISTRIBUTION.csv")
    df_q = pd.read_csv("results/stage73/STAGE73_QUANTILES.csv")
    df_ext = pd.read_csv("results/stage73/STAGE73_EXTREME_VALUE.csv")
    df_lat = pd.read_csv("results/stage73/STAGE73_LATENT_CORRECTION.csv")
    df_conf = pd.read_csv("results/stage73/STAGE73_CONFORMAL_CALIBRATION.csv")
    df_s72 = pd.read_csv("results/stage72/STAGE72_OOF_PREDICTIONS.csv")
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    y_s72 = df_s72['y_stage72'].values
    groups = df_dev['complex_id'].values
    N = len(df_dev)
    
    c_transported = df_conf['c_transported'].values
    is_transported = df_conf['is_transported'].values
    y_s73 = y_s66 + c_transported
    
    res_s66 = y_true - y_s66
    res_s72 = y_true - y_s72
    res_s73 = y_true - y_s73
    
    sse_s66 = float(np.sum(res_s66**2))
    sse_s72 = float(np.sum(res_s72**2))
    sse_s73 = float(np.sum(res_s73**2))
    
    sst_dev = float(np.sum((y_true - np.mean(y_true))**2))
    r2_s66 = 1.0 - sse_s66 / sst_dev
    r2_s72 = 1.0 - sse_s72 / sst_dev
    r2_s73 = 1.0 - sse_s73 / sst_dev
    
    mae_s66 = float(np.mean(np.abs(res_s66)))
    mae_s72 = float(np.mean(np.abs(res_s72)))
    mae_s73 = float(np.mean(np.abs(res_s73)))
    
    rmse_s66 = float(np.sqrt(np.mean(res_s66**2)))
    rmse_s72 = float(np.sqrt(np.mean(res_s72**2)))
    rmse_s73 = float(np.sqrt(np.mean(res_s73**2)))
    
    r_s66 = float(np.corrcoef(y_true, y_s66)[0, 1])
    r_s72 = float(np.corrcoef(y_true, y_s72)[0, 1])
    r_s73 = float(np.corrcoef(y_true, y_s73)[0, 1])
    
    # Tail subset performance (|res_s66| >= 1.5)
    tail_mask = np.abs(res_s66) >= 1.5
    sse_tail_s66 = float(np.sum(res_s66[tail_mask]**2))
    sse_tail_s73 = float(np.sum(res_s73[tail_mask]**2))
    sse_norm_s66 = float(np.sum(res_s66[~tail_mask]**2))
    sse_norm_s73 = float(np.sum(res_s73[~tail_mask]**2))
    
    print("\n  Development OOF Performance Summary (N=1180):")
    print(f"    Stage 66 Baseline: SSE = {sse_s66:9.2f} | R² = {r2_s66:.4f} | MAE = {mae_s66:.4f} | RMSE = {rmse_s66:.4f} | r = {r_s66:.4f}")
    print(f"    Stage 72 Baseline: SSE = {sse_s72:9.2f} | R² = {r2_s72:.4f} | MAE = {mae_s72:.4f} | RMSE = {rmse_s72:.4f} | r = {r_s72:.4f}")
    print(f"    Stage 73 System:   SSE = {sse_s73:9.2f} | R² = {r2_s73:.4f} | MAE = {mae_s73:.4f} | RMSE = {rmse_s73:.4f} | r = {r_s73:.4f}")
    print(f"    dSSE vs Stage 66:  {sse_s73 - sse_s66:+9.2f}")
    print(f"    dSSE vs Stage 72:  {sse_s73 - sse_s72:+9.2f}")
    print(f"    Tail SSE Delta:    {sse_tail_s73 - sse_tail_s66:+9.2f} (from {sse_tail_s66:.1f} to {sse_tail_s73:.1f})")
    print(f"    Normal SSE Delta:  {sse_norm_s73 - sse_norm_s66:+9.2f} (from {sse_norm_s66:.1f} to {sse_norm_s73:.1f})")
    print(f"    Active Transport:  {float(np.mean(is_transported)*100):.1f}%\n")
    
    df_oof = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(N)],
        "complex_id": df_dev['complex_id'],
        "y_true": y_true,
        "y_stage66": y_s66,
        "y_stage72": y_s72,
        "y_stage73": y_s73,
        "residual_s66": res_s66,
        "residual_s73": res_s73,
        "correction_transported": c_transported,
        "is_transported": is_transported,
        "expected_residual": df_dist['expected_signed_e'],
        "prob_extreme": df_dist['prob_abs_ge_2'],
        "q10": df_q['q10'],
        "q90": df_q['q90']
    })
    
    out_csv = "results/stage73/STAGE73_OOF_PREDICTIONS.csv"
    df_oof.to_csv(out_csv, index=False)
    print(f"  Saved OOF predictions: {out_csv}")
    
    metrics = {
        "n_samples": N,
        "sse_stage66": sse_s66,
        "sse_stage72": sse_s72,
        "sse_stage73": sse_s73,
        "delta_sse_vs_s66": sse_s73 - sse_s66,
        "delta_sse_vs_s72": sse_s73 - sse_s72,
        "r2_stage66": r2_s66,
        "r2_stage73": r2_s73,
        "mae_stage66": mae_s66,
        "mae_stage73": mae_s73,
        "rmse_stage66": rmse_s66,
        "rmse_stage73": rmse_s73,
        "tail_sse_s66": sse_tail_s66,
        "tail_sse_s73": sse_tail_s73,
        "delta_tail_sse": sse_tail_s73 - sse_tail_s66,
        "normal_sse_s66": sse_norm_s66,
        "normal_sse_s73": sse_norm_s73,
        "delta_normal_sse": sse_norm_s73 - sse_norm_s66,
        "active_transport_rate_pct": float(np.mean(is_transported) * 100)
    }
    with open("results/stage73/stage73_oof_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
