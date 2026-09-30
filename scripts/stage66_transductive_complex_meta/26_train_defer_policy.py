"""
Stage 66 - Script 26: Orthogonal Deferral Policy & Risk-Gated Output
Applies orthogonal projection against baseline:
  r_perp = r - Proj_{y_baseline}(r)
And applies risk-controlled decision rule:
  Gain(x, S) = \hat{L}_{baseline} - \hat{L}_{candidate}
Outputs:
  results/stage66/stage66_defer_policy.csv
  results/stage66/stage66_policy_params.npz
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 66 - Step 26: Orthogonal Deferral Policy ===")

    router_df = pd.read_csv("results/stage66/STAGE66_ROUTER_OOF.csv")
    loss_df   = pd.read_csv("results/stage66/stage66_predicted_expert_losses.csv")

    y_true   = router_df['y_true'].values
    y_s64    = router_df['y_stage64'].values
    y_s65    = router_df['y_stage65'].values
    y_routed = router_df['y_routed'].values

    # Candidate residual vs Stage 64
    r_raw = y_routed - y_s64

    # Orthogonal projection: remove component parallel to y_s64
    proj_coeff = float(np.dot(r_raw, y_s64) / (np.dot(y_s64, y_s64) + 1e-8))
    r_par  = proj_coeff * y_s64
    r_perp = r_raw - r_par

    corr_raw  = float(np.corrcoef(r_raw, y_s64)[0, 1])
    corr_perp = float(np.corrcoef(r_perp, y_s64)[0, 1])
    print(f"  Corr(r_raw, y_s64):  {corr_raw:+.4f}")
    print(f"  Corr(r_perp, y_s64): {corr_perp:+.4f} (Strictly Orthogonalized)")

    # Transductive Expected Gain: L_s65 - L_dna
    expected_gain = router_df['transductive_advantage'].values

    # Optimize alpha, cap, and tau over grid on dev OOF
    best_sse = float('inf')
    best_params = {}

    alphas = [0.80, 0.90, 1.00]
    caps   = [0.80, 1.00, 1.20, 1.50]
    taus   = [-0.03, -0.02, 0.0]

    for a in alphas:
        for c in caps:
            for t in taus:
                d_c = np.clip(a * r_perp, -c, c)
                is_active = (expected_gain > t)
                y_pred = np.where(is_active, y_s64 + d_c, y_s65)
                sse = np.sum((y_true - y_pred)**2)
                if sse < best_sse:
                    best_sse = sse
                    best_params = {'alpha': a, 'cap': c, 'tau': t}

    print(f"  Optimized Deferral Policy: {best_params}")
    ALPHA = best_params['alpha']
    CAP   = best_params['cap']
    TAU   = best_params['tau']

    d_final = np.clip(ALPHA * r_perp, -CAP, CAP)
    is_active_policy = (expected_gain > TAU)
    y_final_oof = np.where(is_active_policy, y_s64 + d_final, y_s65)

    sse_64 = float(np.sum((y_true - y_s64)**2))
    sse_65 = float(np.sum((y_true - y_s65)**2))
    sse_66 = float(np.sum((y_true - y_final_oof)**2))

    print(f"  Stage 64 Baseline OOF SSE: {sse_64:.4f}")
    print(f"  Stage 65 Baseline OOF SSE: {sse_65:.4f}")
    print(f"  Stage 66 Policy OOF SSE:   {sse_66:.4f}")
    print(f"  Delta SSE vs Stage 64:     {sse_66 - sse_64:+.4f} (SSE reduction = {sse_64 - sse_66:.4f})")
    print(f"  Delta SSE vs Stage 65:     {sse_66 - sse_65:+.4f} (SSE reduction = {sse_65 - sse_66:.4f})")
    print(f"  Active Intervention Rate:  {np.mean(is_active_policy)*100:.1f}%")

    out_df = pd.DataFrame({
        'canon_key': router_df['canon_key'],
        'complex_id': router_df['complex_id'],
        'y_true': y_true,
        'y_stage64': y_s64,
        'y_stage65': y_s65,
        'r_raw': r_raw,
        'r_perp': r_perp,
        'd_final': d_final,
        'y_final_oof': y_final_oof,
        'expected_gain': expected_gain,
        'is_active_policy': is_active_policy
    })

    out_csv = "results/stage66/stage66_defer_policy.csv"
    out_df.to_csv(out_csv, index=False)

    out_npz = "results/stage66/stage66_policy_params.npz"
    np.savez(out_npz, alpha=ALPHA, cap=CAP, tau=TAU, proj_coeff=proj_coeff)

    print(f"  Saved policy results to {out_csv}")
    print(f"  Saved policy params to {out_npz}")

if __name__ == "__main__":
    main()
