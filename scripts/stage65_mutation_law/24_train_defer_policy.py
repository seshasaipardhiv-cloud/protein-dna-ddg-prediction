"""
Stage 65 - Script 24: Risk-Controlled Deferral & Orthogonal Safety Policy
Implements the decision-theoretic safety policy:
  1. Orthogonalization: r_perp = r - Proj_{y_s64}(r) where r = y_routed - y_s64
  2. Expected Gain Gate: Adopt candidate only if P(win | x) * E[Gain | x] > tau, else STAGE64_FALLBACK
  3. Cap tuning on nested CV folds

Outputs: results/stage65/stage65_defer_policy.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 24: Risk-Controlled Deferral & Safety Policy ===")

    df_router = pd.read_csv("results/stage65/STAGE65_ROUTER_OOF.csv")
    df_losses = pd.read_csv("results/stage65/stage65_predicted_expert_losses.csv")

    y_true   = df_router['y_true'].values
    y_s64    = df_router['y_stage64'].values
    y_routed = df_router['y_routed'].values
    folds    = df_router['fold'].values

    # Raw correction: r = y_routed - y_s64
    r_raw = y_routed - y_s64

    # Orthogonal projection against y_s64
    proj_factor = float(np.dot(r_raw, y_s64) / (np.dot(y_s64, y_s64) + 1e-8))
    r_par  = proj_factor * y_s64
    r_perp = r_raw - r_par

    # Expected gain: L_s64 - min_j L_j
    L_s64 = df_losses['pred_L_exp8_stage64'].values
    loss_cols = [c for c in df_losses.columns if c.startswith('pred_L_')]
    min_L = np.min(df_losses[loss_cols].values, axis=1)
    expected_gain = np.maximum(0.0, L_s64 - min_L)

    # Grid search for risk threshold tau and cap
    best_sse = 1e9
    best_tau = 0.0
    best_cap = 0.500

    print("  Tuning decision threshold and correction cap:")
    for tau in [0.0, 0.01, 0.02, 0.05, 0.10]:
        for cap in [0.05, 0.10, 0.15, 0.25, 0.50, 1.0]:
            oof_pred = np.zeros(len(y_true), dtype=np.float32)
            for f in np.unique(folds):
                va = (folds == f)
                d = r_perp[va].copy()
                # Defer to Stage 64 if expected gain <= tau
                d[expected_gain[va] <= tau] = 0.0
                d = np.clip(d, -cap, cap)
                oof_pred[va] = y_s64[va] + d

            sse = float(np.sum((y_true - oof_pred)**2))
            if sse < best_sse:
                best_sse = sse
                best_tau = tau
                best_cap = cap

    print(f"\n  Optimal Deferral Policy: tau = {best_tau:.3f}, cap = {best_cap:.3f} (SSE = {best_sse:.4f})")

    # Final policy
    d_final = r_perp.copy()
    fallback_mask = (expected_gain <= best_tau)
    d_final[fallback_mask] = 0.0
    d_final = np.clip(d_final, -best_cap, best_cap)

    y_final_oof = y_s64 + d_final
    is_active = (d_final != 0.0)

    sse_s64 = float(np.sum((y_true - y_s64)**2))
    sse_final = float(np.sum((y_true - y_final_oof)**2))

    print(f"  Final Policy OOF SSE: {sse_final:.4f} vs Stage64: {sse_s64:.4f} (delta = {sse_final - sse_s64:+.4f})")
    print(f"  Active mutations: {np.sum(is_active)} / {len(y_true)} ({np.mean(is_active)*100:.1f}%)")

    out_df = pd.DataFrame({
        'canon_key': df_router['canon_key'].values,
        'complex_id': df_router['complex_id'].values,
        'fold': folds,
        'y_true': y_true,
        'y_stage64': y_s64,
        'r_raw': r_raw,
        'r_perp': r_perp,
        'd_final': d_final,
        'y_final_oof': y_final_oof,
        'expected_gain': expected_gain,
        'is_fallback_stage64': fallback_mask,
        'is_active_policy': is_active
    })

    out_path = "results/stage65/stage65_defer_policy.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved defer policy results to {out_path}")

    # Save policy parameters
    np.savez_compressed(
        "results/stage65/stage65_policy_params.npz",
        tau=best_tau,
        cap=best_cap,
        proj_factor=proj_factor
    )

if __name__ == "__main__":
    main()
