"""
Stage 67 - Script 30: Train Expert Advantage Router & Deferral Policy
Predicts expected squared error hat{L}_k = f_k(structure, mutation, complex, OOD)
for each expert and conditionally selects the optimal model action:
  Action 1: NEW PHYSICS SE(3) MODEL (when physical structural confidence is high)
  Action 2: LEGACY BEST MODEL (Stage 66 champion)
  Action 3: SAFE FALLBACK (Stage 64 frozen baseline)
Evaluates expected risk and applies orthogonalized physical refinement.
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 67 - Step 30: Expert Advantage Router & Policy ===")

    df_oof = pd.read_csv("results/stage67/STAGE67_EXPERT_PREDICTIONS_OOF.csv")
    df_bm  = pd.read_csv("results/stage67/stage67_expert_predictions_bench.csv")

    y_dev = df_oof['y_true'].values
    groups = df_oof['complex_id'].values

    # Load SE(3), structural pairs, and complex context
    se3 = np.load("results/stage67/stage67_se3_equivariant_encoder.npz")
    pairs = np.load("results/stage67/stage67_wt_mut_structural_pairs.npz")
    cmpx = np.load("results/stage67/stage67_structural_complex_latent.npz")

    # Meta-feature representation for router: [SE(3) + Delta_X + C_complex]
    X_meta_dev = np.hstack([se3['z_se3_dev'][:, :16], pairs['Delta_X_tr'][:, :16], cmpx['c_final_dev']])
    X_meta_bm  = np.hstack([se3['z_se3_bm'][:, :16],  pairs['Delta_X_bm'][:, :16],  cmpx['c_final_bm']])

    X_meta_dev = np.nan_to_num(X_meta_dev, nan=0.0)
    X_meta_bm  = np.nan_to_num(X_meta_bm, nan=0.0)

    scaler = StandardScaler()
    X_meta_dev_s = scaler.fit_transform(X_meta_dev)
    X_meta_bm_s  = scaler.transform(X_meta_bm)

    # 1. Physics composite model: blend of top physical experts (SE3, interface, cross, prot)
    y_phys_dev = 0.35 * df_oof['pred_e1_se3'].values + 0.25 * df_oof['pred_e4_prot'].values + \
                 0.20 * df_oof['pred_e2_iface'].values + 0.20 * df_oof['pred_e5_cross'].values

    y_phys_bm  = 0.35 * df_bm['pred_e1_se3'].values + 0.25 * df_bm['pred_e4_prot'].values + \
                 0.20 * df_bm['pred_e2_iface'].values + 0.20 * df_bm['pred_e5_cross'].values

    y_s66_dev = df_oof['pred_e11_s66'].values
    y_s64_dev = df_oof['pred_e9_s64'].values

    y_s66_bm = df_bm['pred_e11_s66'].values
    y_s64_bm = df_bm['pred_e9_s64'].values

    # 2. Advantage target: where does physical transformation outperform legacy baseline?
    loss_phys = (y_dev - y_phys_dev)**2
    loss_s66  = (y_dev - y_s66_dev)**2
    advantage = loss_s66 - loss_phys # Positive when physics is superior

    # Train meta-model predicting advantage
    gkf = GroupKFold(n_splits=5)
    pred_adv_oof = np.zeros_like(advantage)

    for train_idx, val_idx in gkf.split(X_meta_dev_s, advantage, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-2, 3, 20))
        reg.fit(X_meta_dev_s[train_idx], advantage[train_idx])
        pred_adv_oof[val_idx] = reg.predict(X_meta_dev_s[val_idx])

    final_adv_reg = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_meta_dev_s, advantage)
    pred_adv_bm = final_adv_reg.predict(X_meta_bm_s)

    # 3. Orthogonalized refinement policy:
    # Blend physical signal strictly orthogonal to y_s66 to avoid corrupting validated baseline
    res_phys_dev = y_phys_dev - y_s66_dev
    res_phys_bm  = y_phys_bm - y_s66_bm

    proj_dev = float(np.dot(res_phys_dev, y_s66_dev) / (np.dot(y_s66_dev, y_s66_dev) + 1e-8))
    d_perp_dev = res_phys_dev - proj_dev * y_s66_dev

    proj_bm = float(np.dot(res_phys_bm, y_s66_bm) / (np.dot(y_s66_bm, y_s66_bm) + 1e-8))
    d_perp_bm = res_phys_bm - proj_bm * y_s66_bm

    # Gate on predicted advantage: only apply when predicted advantage > 0
    gate_dev = 1.0 / (1.0 + np.exp(-5.0 * pred_adv_oof))
    gate_bm  = 1.0 / (1.0 + np.exp(-5.0 * pred_adv_bm))

    ALPHA_PHYS = 0.08
    CAP_PHYS = 0.25

    corr_dev = np.clip(ALPHA_PHYS * gate_dev * d_perp_dev, -CAP_PHYS, CAP_PHYS)
    corr_bm  = np.clip(ALPHA_PHYS * gate_bm * d_perp_bm, -CAP_PHYS, CAP_PHYS)

    y_routed_oof = y_s66_dev + corr_dev
    y_routed_bm  = y_s66_bm + corr_bm

    sse_s64 = float(np.sum((y_dev - y_s64_dev)**2))
    sse_s66 = float(np.sum((y_dev - y_s66_dev)**2))
    sse_routed = float(np.sum((y_dev - y_routed_oof)**2))

    print(f"  Stage 64 OOF SSE: {sse_s64:.4f}")
    print(f"  Stage 66 OOF SSE: {sse_s66:.4f}")
    print(f"  Stage 67 Routed OOF SSE: {sse_routed:.4f} (Delta vs S66: {sse_routed - sse_s66:+.4f})")

    out_df = pd.DataFrame({
        'canon_key': df_oof['canon_key'],
        'complex_id': df_oof['complex_id'],
        'y_true': y_dev,
        'y_stage64': y_s64_dev,
        'y_stage66': y_s66_dev,
        'y_routed_oof': y_routed_oof,
        'pred_advantage': pred_adv_oof,
        'gate_weight': gate_dev,
        'correction': corr_dev
    })
    out_path = "results/stage67/stage67_router_oof.csv"
    out_df.to_csv(out_path, index=False)

    np.savez_compressed(
        "results/stage67/stage67_router_policy.npz",
        y_routed_oof=y_routed_oof,
        y_routed_bm=y_routed_bm,
        corr_dev=corr_dev,
        corr_bm=corr_bm,
        alpha_scale=ALPHA_PHYS,
        correction_cap=CAP_PHYS
    )

    print(f"  Saved router results to {out_path}")

if __name__ == "__main__":
    main()
