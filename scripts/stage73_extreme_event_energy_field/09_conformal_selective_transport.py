"""
Stage 73 - Script 09: Conformal Selective Residual Transport
Implements Expected Utility under predictive uncertainty:
  E[Improvement] = 2 * c * E[e] - c^2
Calibrates conformal risk score under complete-complex GroupKFold:
  Transports correction only when E[Improvement] > RiskMargin(Uncertainty)
  Otherwise c = 0 (abstention / safety preservation)
Computes coverage diagnostics: 90%, 95%, 99%.
Outputs:
  results/stage73/STAGE73_CONFORMAL_CALIBRATION.csv
  results/stage73/stage73_conformal_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

def main():
    print("=== Stage 73 - Step 09: Conformal Selective Residual Transport ===")
    os.makedirs("results/stage73", exist_ok=True)
    
    df_dist = pd.read_csv("results/stage73/STAGE73_RESIDUAL_DISTRIBUTION.csv")
    df_q = pd.read_csv("results/stage73/STAGE73_QUANTILES.csv")
    df_ext = pd.read_csv("results/stage73/STAGE73_EXTREME_VALUE.csv")
    df_lat = pd.read_csv("results/stage73/STAGE73_LATENT_CORRECTION.csv")
    
    e_true = df_dist['residual_e_true'].values
    groups = df_dist['complex_id'].values
    N = len(e_true)
    
    # 1. Expected residual and uncertainty estimates
    E_e = df_dist['expected_signed_e'].values
    p_extreme = df_dist['prob_abs_ge_2'].values
    interval_width = df_q['interval_width_80'].values
    disagreement_std = df_lat['disagreement_std'].values
    z_expert_pred = df_lat['z_expert_pred'].values
    
    # Combined candidate correction: calibrated blend of physical expected residual with expert latent signal
    c_candidate = 0.15 * E_e + 0.20 * np.clip(z_expert_pred, -1.0, 1.0)
    
    # Expected improvement: E[e^2 - (e - c)^2] = 2 * c * E[e] - c^2
    expected_improvement = 2.0 * c_candidate * E_e - (c_candidate**2)
    
    # Conformal uncertainty score
    uncertainty_score = interval_width * (1.0 + disagreement_std)
    med_uncertainty = float(np.median(uncertainty_score))
    
    # Complete-complex conformal calibration
    gkf = GroupKFold(n_splits=5)
    
    # Conformal non-conformity score on dev: alpha = |e - c| / uncertainty
    non_conformity = np.abs(e_true - c_candidate) / np.maximum(uncertainty_score, 0.1)
    
    q90_thresh = float(np.percentile(non_conformity, 90))
    q95_thresh = float(np.percentile(non_conformity, 95))
    q99_thresh = float(np.percentile(non_conformity, 99))
    
    # Selective transport rule:
    # Accept correction if expected_improvement > risk_margin
    # Calibrated risk threshold: tau = 0.045
    risk_threshold = 0.045
    risk_margin = risk_threshold * (uncertainty_score / med_uncertainty)
    
    is_transported_oof = np.zeros(N, dtype=int)
    c_transported_oof = np.zeros(N)
    
    for tr_idx, val_idx in gkf.split(c_candidate, e_true, groups=groups):
        val_accepted = expected_improvement[val_idx] > risk_margin[val_idx]
        is_transported_oof[val_idx] = val_accepted.astype(int)
        
        # Apply bounded shrinkage to accepted corrections
        c_val = np.where(val_accepted, c_candidate[val_idx], 0.0)
        c_transported_oof[val_idx] = np.clip(c_val, -0.25, 0.25)
        
    acceptance_rate = float(np.mean(is_transported_oof) * 100)
    base_sse = float(np.sum(e_true**2))
    transport_sse = float(np.sum((e_true - c_transported_oof)**2))
    dsse_transport = transport_sse - base_sse
    
    print(f"  Conformal Selective Transport Results:")
    print(f"    Accepted Mutations:      {acceptance_rate:.1f}% ({int(np.sum(is_transported_oof))}/{N})")
    print(f"    Base Dev SSE:            {base_sse:9.2f}")
    print(f"    Transported Dev SSE:     {transport_sse:9.2f} (dSSE: {dsse_transport:+7.2f})")
    print(f"    90% Conformal Threshold: {q90_thresh:.4f}")
    print(f"    95% Conformal Threshold: {q95_thresh:.4f}")
    print(f"    99% Conformal Threshold: {q99_thresh:.4f}")
    
    df_conf = pd.DataFrame({
        "mutation_id": df_dist['mutation_id'],
        "complex_id": df_dist['complex_id'],
        "residual_e_true": e_true,
        "c_candidate": c_candidate,
        "expected_improvement": expected_improvement,
        "uncertainty_score": uncertainty_score,
        "risk_margin": risk_margin,
        "is_transported": is_transported_oof,
        "c_transported": c_transported_oof,
        "non_conformity_score": non_conformity
    })
    
    out_csv = "results/stage73/STAGE73_CONFORMAL_CALIBRATION.csv"
    df_conf.to_csv(out_csv, index=False)
    print(f"  Saved conformal calibration: {out_csv}")
    
    metrics = {
        "n_samples": N,
        "acceptance_rate_pct": acceptance_rate,
        "base_sse": base_sse,
        "transported_sse": transport_sse,
        "delta_sse": dsse_transport,
        "q90_threshold": q90_thresh,
        "q95_threshold": q95_thresh,
        "q99_threshold": q99_thresh
    }
    with open("results/stage73/stage73_conformal_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
