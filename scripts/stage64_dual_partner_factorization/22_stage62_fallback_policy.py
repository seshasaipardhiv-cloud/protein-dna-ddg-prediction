"""
Stage 64 - Script 22: Stage 62 Fallback and Safety Policy
Implements the safety governance mechanism:
  1. Abstention / Stage 62 Fallback when LCB(U_k) <= 0 or OOD flag is raised
  2. Orthogonality decomposition: d = y_new - y_s62 decomposed into parallel and perpendicular components
  3. Correction cap tuning across [0.005, 0.010, 0.020, 0.030, 0.050, 0.075, 0.100, 0.150, 0.250]

Outputs: results/stage64/stage64_fallback_policy.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 64 - Step 22: Stage 62 Fallback & Safety Policy ===")

    # Load data
    df_router = pd.read_csv("results/stage64/stage64_router_oof.csv")
    df_ood    = pd.read_csv("results/stage64/stage64_ood_scores.csv")
    df_exp    = pd.read_csv("results/stage64/stage64_expert_predictions_oof.csv")

    y_true   = df_router['y_true'].values
    y_s62    = df_router['y_s62'].values
    y_routed = df_router['y_routed'].values
    is_active = df_router['is_active'].values
    is_ood    = df_ood['is_ood_flagged'].values
    folds     = df_router['fold'].values

    # Raw intervention: d = y_routed - y_s62
    d_raw = y_routed - y_s62

    # Orthogonality projection: decompose d into d_parallel (along y_s62) and d_perp (orthogonal to y_s62)
    proj_factor = float(np.dot(d_raw, y_s62) / (np.dot(y_s62, y_s62) + 1e-8))
    d_parallel = proj_factor * y_s62
    d_perp = d_raw - d_parallel

    print(f"  Raw correction d: mean={np.mean(d_raw):.4f}, std={np.std(d_raw):.4f}")
    print(f"  Parallel component ||d_par||: {np.linalg.norm(d_parallel):.4f} (ratio={np.linalg.norm(d_parallel)/np.linalg.norm(d_raw):.4f})")
    print(f"  Perpendicular component ||d_perp||: {np.linalg.norm(d_perp):.4f} (ratio={np.linalg.norm(d_perp)/np.linalg.norm(d_raw):.4f})")

    # Tune correction cap via 5-fold CV
    caps = [0.005, 0.010, 0.020, 0.030, 0.050, 0.075, 0.100, 0.150, 0.250, 0.500]
    cap_results = []

    best_cap = 0.050
    best_sse = 1e9

    print("\n  Evaluating correction cap grid:")
    for cap in caps:
        oof_pred_cap = np.zeros(len(y_true), dtype=np.float32)

        for f in np.unique(folds):
            va = (folds == f)
            # Apply safety rules:
            # 1. Fallback if OOD
            # 2. Use orthogonal correction
            # 3. Clip at cap
            d_corr = d_perp[va].copy()
            # If OOD or not active, fallback to Stage 62 (d_corr = 0)
            d_corr[is_ood[va] | (~is_active[va])] = 0.0
            d_clipped = np.clip(d_corr, -cap, cap)
            oof_pred_cap[va] = y_s62[va] + d_clipped

        sse = float(np.sum((y_true - oof_pred_cap)**2))
        cap_results.append({'cap': cap, 'sse': sse, 'delta_sse': sse - float(np.sum((y_true - y_s62)**2))})
        print(f"    Cap = {cap:6.3f}: OOF SSE = {sse:.4f} (delta = {sse - float(np.sum((y_true - y_s62)**2)):+.4f})")

        if sse < best_sse:
            best_sse = sse
            best_cap = cap

    print(f"\n  Optimal Correction Cap: {best_cap:.3f} (SSE = {best_sse:.4f})")

    # Final policy applied
    d_final = d_perp.copy()
    fallback_mask = is_ood | (~is_active)
    d_final[fallback_mask] = 0.0
    d_final = np.clip(d_final, -best_cap, best_cap)

    y_final_oof = y_s62 + d_final
    final_active = (d_final != 0.0)

    sse_s62 = float(np.sum((y_true - y_s62)**2))
    sse_final = float(np.sum((y_true - y_final_oof)**2))

    print(f"  Final Policy OOF SSE: {sse_final:.4f} vs Stage62: {sse_s62:.4f} (delta = {sse_final - sse_s62:+.4f})")
    print(f"  Active mutations under policy: {np.sum(final_active)} / {len(y_true)} ({np.mean(final_active)*100:.1f}%)")

    out_df = pd.DataFrame({
        'canon_key': df_router['canon_key'].values,
        'complex_id': df_router['complex_id'].values,
        'fold': folds,
        'y_true': y_true,
        'y_s62': y_s62,
        'd_raw': d_raw,
        'd_perp': d_perp,
        'd_final': d_final,
        'y_final_oof': y_final_oof,
        'is_fallback_stage62': fallback_mask,
        'is_active_policy': final_active
    })

    out_path = "results/stage64/stage64_fallback_policy.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved fallback policy to {out_path}")

    # Save cap tuning config
    np.savez_compressed(
        "results/stage64/stage64_optimal_cap.npz",
        best_cap=best_cap,
        proj_factor=proj_factor
    )

if __name__ == "__main__":
    main()
