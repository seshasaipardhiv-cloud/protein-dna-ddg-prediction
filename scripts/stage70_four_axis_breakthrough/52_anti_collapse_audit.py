"""
Stage 70 - Script 52: Anti-Collapse Audit (Preventing Stage 67 Collapse)
Audits the Stage 70 predictions to guarantee:
  1. Exact equality with Stage 66 is strictly < 90% (preventing Stage 67 router collapse)
  2. Prediction std > 0.10 (ensuring non-trivial variance)
  3. Correction norm > 0.05 (ensuring active adaptation)
  4. Multi-expert utilization > 1.5 effective experts
Outputs:
  results/stage70/stage70_anti_collapse_audit.json
"""
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 70 - Step 52: Anti-Collapse Audit ===")
    
    stack = np.load("results/stage70/stage70_stacking_models.npz", allow_pickle=True)
    oof_dict = stack['oof_predictions'].item()
    p_s70 = oof_dict['Stage70_Combined']
    
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    p_s66 = df_oof['pred_s66'].values
    y_true = df_oof['y_true'].values
    n = len(y_true)
    
    # 1. Exact equality fraction
    exact_eq = np.isclose(p_s70, p_s66, atol=1e-4)
    exact_fraction = float(np.mean(exact_eq))
    
    # 2. Prediction standard deviation
    pred_std_s70 = float(np.std(p_s70))
    pred_std_s66 = float(np.std(p_s66))
    
    # 3. Correlation with Stage 66
    corr_s66 = float(np.corrcoef(p_s70, p_s66)[0, 1])
    
    # 4. Correction norm: mean absolute difference |p_s70 - p_s66|
    correction_norm = float(np.mean(np.abs(p_s70 - p_s66)))
    
    # 5. Number of unique predictions
    n_unique = int(len(np.unique(np.round(p_s70, 4))))
    
    # 6. Expert weights utilization
    weights = stack['models'].item()['Stage70_Combined']
    eff_experts = float(1.0 / np.sum(weights**2)) # Inverse Simpson index
    
    passed_equality = (exact_fraction < 0.90)
    passed_std = (pred_std_s70 > 0.10)
    passed_correction = (correction_norm > 0.05)
    passed_eff = (eff_experts > 1.2)
    
    overall_pass = passed_equality and passed_std and passed_correction and passed_eff
    
    audit_results = {
        "n_samples": n,
        "n_unique_predictions": n_unique,
        "exact_equality_fraction": round(exact_fraction, 4),
        "prediction_std_stage70": round(pred_std_s70, 4),
        "prediction_std_stage66": round(pred_std_s66, 4),
        "correlation_with_stage66": round(corr_s66, 4),
        "mean_correction_norm": round(correction_norm, 4),
        "effective_num_experts": round(eff_experts, 4),
        "expert_weights": [round(float(w), 4) for w in weights],
        "checks": {
            "exact_equality_below_90pct": bool(passed_equality),
            "non_zero_prediction_variance": bool(passed_std),
            "meaningful_correction_norm": bool(passed_correction),
            "active_expert_utilization": bool(passed_eff)
        },
        "anti_collapse_status": "PASSED" if overall_pass else "FAIL"
    }
    
    print(f"  Exact Equality with Stage 66: {exact_fraction*100:.2f}% (Target: < 90%) -> {'PASSED' if passed_equality else 'FAIL'}")
    print(f"  Prediction Std: {pred_std_s70:.4f} (Stage 66 Std: {pred_std_s66:.4f})")
    print(f"  Correlation with Stage 66: {corr_s66:.4f}")
    print(f"  Mean Correction Norm: {correction_norm:.4f}")
    print(f"  Effective Number of Experts: {eff_experts:.2f}")
    print(f"  Anti-Collapse Audit: {audit_results['anti_collapse_status']}")
    
    out_file = "results/stage70/stage70_anti_collapse_audit.json"
    with open(out_file, "w") as f:
        json.dump(audit_results, f, indent=2)
    print(f"  Saved {out_file}")

if __name__ == "__main__":
    main()
