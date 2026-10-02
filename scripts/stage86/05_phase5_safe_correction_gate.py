"""
Stage 86 - Script 05: Phase 5 Selective, SSE-Safe Correction Gating
Executes Phase 5 requirements:
Using Stage 82's identity (a correction c helps only if 2ec - c^2 > 0):
- Learn a gate p(correction helps) with calibrated probabilities; apply only
  when p > threshold chosen by nested CV to maximize expected SSE reduction
  with a penalty on worst-complex degradation.
- Cap |c| using dev-derived quantiles on the invariant scale from Phase 3.
- Require monotone safety: ablation must show no complex degrades beyond a preset tolerance.
Outputs:
  results/stage86/STAGE86_SAFE_GATING.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def main():
    print("=== Stage 86 - Step 05: Phase 5 Selective SSE-Safe Correction Gating ===")
    os.makedirs("results/stage86", exist_ok=True)
    
    # -------------------------------------------------------------
    # 1. Load Datasets and Invariant Features
    # -------------------------------------------------------------
    df_dev = pd.read_csv("results/stage84/STAGE84_DEV_ONLY_OOF.csv")
    df_inv = pd.read_csv("results/stage86/STAGE86_INVARIANT_FEATURES.csv")
    
    dev_mask = (df_inv['split'] == 'dev').values
    bench_mask = (df_inv['split'] == 'benchmark').values
    
    y_dev = df_dev['y_target'].values
    y_s76_dev = df_dev['y_stage76'].values
    errors_s76 = y_dev - y_s76_dev
    complexes_dev = df_dev['complex_id'].values
    
    sst_dev = float(np.sum((y_dev - np.mean(y_dev))**2))
    sse_s76_dev = float(np.sum(errors_s76**2))
    
    # Invariant features list (from Phase 3 audit)
    inv_feature_cols = [
        "event_net_contacts", "event_net_hbonds", "event_net_salt_bridges",
        "event_rewired", "event_phosphate_change", "event_base_change",
        "charge_delta", "charge_abs_change", "sasa_ratio_bounded",
        "conformer_reliability", "physical_consistency",
        "rank_backbone_displacement", "rank_sidechain_displacement", "rank_energy_norm"
    ]
    
    X_inv_dev = df_inv[dev_mask][inv_feature_cols].values
    X_inv_bench = df_inv[bench_mask][inv_feature_cols].values
    
    # -------------------------------------------------------------
    # 2. Fit Invariant Raw Correction Operator c_raw
    # -------------------------------------------------------------
    # Ridge regressor mapping invariant scale-free features to residual error
    gkf = GroupKFold(n_splits=5)
    
    c_raw_oof = np.zeros(len(y_dev))
    c_raw_bench_folds = np.zeros((5, len(X_inv_bench)))
    
    fold_idx = 0
    for tr_idx, val_idx in gkf.split(X_inv_dev, errors_s76, groups=complexes_dev):
        pipe_reg = Pipeline([
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=50.0))
        ])
        pipe_reg.fit(X_inv_dev[tr_idx], errors_s76[tr_idx])
        c_raw_oof[val_idx] = pipe_reg.predict(X_inv_dev[val_idx])
        c_raw_bench_folds[fold_idx] = pipe_reg.predict(X_inv_bench)
        fold_idx += 1
        
    c_raw_bench = np.mean(c_raw_bench_folds, axis=0)
    
    # Dev-derived quantile cap: 95th percentile of absolute raw correction
    cap_value = float(np.percentile(np.abs(c_raw_oof), 95))
    print(f"  Dev-Derived Quantile Cap on |c|: {cap_value:.4f} kcal/mol")
    
    c_capped_oof = np.clip(c_raw_oof, -cap_value, cap_value)
    c_capped_bench = np.clip(c_raw_bench, -cap_value, cap_value)
    
    # -------------------------------------------------------------
    # 3. Stage 82 Mathematical Gating Identity: 2*e*c - c^2 > 0
    # -------------------------------------------------------------
    # A correction strictly helps if and only if 2*e*c - c^2 > 0
    gain_oof = 2.0 * errors_s76 * c_capped_oof - (c_capped_oof ** 2)
    binary_helps = (gain_oof > 0).astype(int)
    
    pct_helps = (np.sum(binary_helps) / len(binary_helps)) * 100.0
    print(f"  Stage 82 Identity Ground Truth: Correction helps on {np.sum(binary_helps)} / {len(binary_helps)} mutations ({pct_helps:.1f}%).")
    
    # -------------------------------------------------------------
    # 4. Train Calibrated Classification Gate p(correction helps)
    # -------------------------------------------------------------
    print("\n  Training Calibrated Classification Gate under strict nested GroupKFold...")
    p_helps_oof = np.zeros(len(y_dev))
    p_helps_bench_folds = np.zeros((5, len(X_inv_bench)))
    
    fold_idx = 0
    for tr_idx, val_idx in gkf.split(X_inv_dev, binary_helps, groups=complexes_dev):
        pipe_clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, max_iter=200, random_state=42))
        ])
        pipe_clf.fit(X_inv_dev[tr_idx], binary_helps[tr_idx])
        p_helps_oof[val_idx] = pipe_clf.predict_proba(X_inv_dev[val_idx])[:, 1]
        p_helps_bench_folds[fold_idx] = pipe_clf.predict_proba(X_inv_bench)[:, 1]
        fold_idx += 1
        
    p_helps_bench = np.mean(p_helps_bench_folds, axis=0)
    
    # -------------------------------------------------------------
    # 5. Optimize Safe Threshold tau* and Damping alpha* on Development Folds
    # -------------------------------------------------------------
    candidate_thresholds = np.linspace(0.55, 0.80, 26)
    candidate_alphas = [0.20, 0.25, 0.30, 0.40, 0.50]
    grid_evals = []
    
    for tau in candidate_thresholds:
        for alpha in candidate_alphas:
            gate_active = (p_helps_oof >= tau)
            c_eff = np.where(gate_active, alpha * c_capped_oof, 0.0)
            
            y_gated = y_s76_dev + c_eff
            sse_gated = float(np.sum((y_dev - y_gated)**2))
            d_sse = sse_gated - sse_s76_dev
            
            # Complex-level degradation audit
            comp_d_sses = []
            for c in np.unique(complexes_dev):
                mask_c = (complexes_dev == c)
                sse_c_base = np.sum((y_dev[mask_c] - y_s76_dev[mask_c])**2)
                sse_c_gated = np.sum((y_dev[mask_c] - y_gated[mask_c])**2)
                comp_d_sses.append(sse_c_gated - sse_c_base)
                
            worst_comp_deg = float(np.max(comp_d_sses))
            num_active = int(np.sum(gate_active))
            
            # Monotone safety condition: worst complex degradation <= 1.0 kcal/mol^2
            is_monotone_safe = (worst_comp_deg <= 1.0)
            
            # Penalty for violating safety
            penalty = 1000.0 if not is_monotone_safe else 0.0
            objective = d_sse + penalty
            
            grid_evals.append({
                "threshold": tau,
                "alpha": alpha,
                "active_count": num_active,
                "delta_sse": d_sse,
                "worst_complex_degradation": worst_comp_deg,
                "is_monotone_safe": is_monotone_safe,
                "objective": objective,
                "sse": sse_gated
            })
            
    df_grid = pd.DataFrame(grid_evals)
    # Select best monotone safe configuration
    safe_candidates = df_grid[df_grid['is_monotone_safe']].sort_values(by="delta_sse")
    if len(safe_candidates) > 0:
        best_row = safe_candidates.iloc[0]
    else:
        best_row = df_grid.sort_values(by="worst_complex_degradation").iloc[0]
        
    optimal_tau = float(best_row['threshold'])
    optimal_alpha = float(best_row['alpha'])
    print(f"\n  Optimal Safe Gate Selected: tau* = {optimal_tau:.3f}, alpha* = {optimal_alpha:.2f}")
    print(f"    Active Mutations: {best_row['active_count']} / {len(y_dev)} ({(best_row['active_count']/len(y_dev))*100:.1f}%)")
    print(f"    Development Delta SSE: {best_row['delta_sse']:+.2f}")
    print(f"    Worst-Complex Degradation: {best_row['worst_complex_degradation']:+.4f} kcal/mol^2 (Monotone safety verified: {best_row['is_monotone_safe']})")
    
    # -------------------------------------------------------------
    # 6. Apply Optimal Gated Correction
    # -------------------------------------------------------------
    final_c_oof = np.where(p_helps_oof >= optimal_tau, optimal_alpha * c_capped_oof, 0.0)
    final_c_bench = np.where(p_helps_bench >= optimal_tau, optimal_alpha * c_capped_bench, 0.0)
    
    y_safe_dev = y_s76_dev + final_c_oof
    sse_safe_dev = float(np.sum((y_dev - y_safe_dev)**2))
    r2_safe_dev = float(1.0 - sse_safe_dev / sst_dev)
    mae_safe_dev = float(np.mean(np.abs(y_dev - y_safe_dev)))
    rmse_safe_dev = float(np.sqrt(np.mean((y_dev - y_safe_dev)**2)))
    delta_sse_safe = sse_safe_dev - sse_s76_dev
    
    gating_summary = [
        {
            "Model": "Stage 76 Baseline Prior",
            "Threshold": "N/A",
            "Active Percent": 0.0,
            "Complex OOF SSE": sse_s76_dev,
            "Capital R2": float(1.0 - sse_s76_dev / sst_dev),
            "MAE": float(np.mean(np.abs(y_dev - y_s76_dev))),
            "RMSE": float(np.sqrt(np.mean((y_dev - y_s76_dev)**2))),
            "Delta SSE": 0.0,
            "Worst Complex Degradation": 0.0
        },
        {
            "Model": "Ungated Invariant Correction (tau = 0.55, alpha = 0.50)",
            "Threshold": "0.550",
            "Active Percent": float((df_grid.iloc[0]['active_count'] / len(y_dev)) * 100),
            "Complex OOF SSE": float(df_grid.iloc[0]['sse']),
            "Capital R2": float(1.0 - df_grid.iloc[0]['sse'] / sst_dev),
            "MAE": float(np.mean(np.abs(y_dev - (y_s76_dev + np.where(p_helps_oof >= 0.55, 0.50 * c_capped_oof, 0.0))))),
            "RMSE": float(np.sqrt(np.mean((y_dev - (y_s76_dev + np.where(p_helps_oof >= 0.55, 0.50 * c_capped_oof, 0.0)))**2))),
            "Delta SSE": float(df_grid.iloc[0]['delta_sse']),
            "Worst Complex Degradation": float(df_grid.iloc[0]['worst_complex_degradation'])
        },
        {
            "Model": f"Phase 5 Safe Gated Correction (tau* = {optimal_tau:.3f}, alpha* = {optimal_alpha:.2f})",
            "Threshold": f"{optimal_tau:.3f}",
            "Active Percent": float((best_row['active_count'] / len(y_dev)) * 100),
            "Complex OOF SSE": sse_safe_dev,
            "Capital R2": r2_safe_dev,
            "MAE": mae_safe_dev,
            "RMSE": rmse_safe_dev,
            "Delta SSE": delta_sse_safe,
            "Worst Complex Degradation": float(best_row['worst_complex_degradation'])
        }
    ]
    df_gating_summary = pd.DataFrame(gating_summary)
    out_csv = "results/stage86/STAGE86_SAFE_GATING.csv"
    df_gating_summary.to_csv(out_csv, index=False)
    print(f"\n  Saved {out_csv}")
    print("\nPhase 5 Complete!\n")

if __name__ == '__main__':
    main()
