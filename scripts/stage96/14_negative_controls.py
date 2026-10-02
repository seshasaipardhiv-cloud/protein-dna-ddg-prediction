#!/usr/bin/env python3
"""
STAGE 96 - STEP 14: STRONG NEGATIVE CONTROLS EXPERIMENT
Evaluates Controls A through G on Development cohort via 5-fold GroupKFold by complex:
  - Control A: Coordinate Noise (arbitrary Gaussian noise perturbation)
  - Control B: Wrong-Complex Conformers (conformers borrowed from a different complex)
  - Control C: Shuffled WT/MUT Pair (breaking state transition Delta Z)
  - Control D: No Conformer Augmentation (single static crystal structure only)
  - Control E: No Domain Alignment (unaligned representation without CORAL)
  - Control F: No Mechanism Auxiliary Loss (without auxiliary multi-task heads)
  - Control G: Random Embedding (pure Gaussian noise vectors in place of representation)
Outputs:
  - results/stage96/STAGE96_NEGATIVE_CONTROLS.csv
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, binomtest
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor

def run_5fold_eval(X_feat, y_res, y_true, y_s76, groups, sst, shrinkage=0.15):
    """Run 5-fold GroupKFold evaluation with standard MLPRegressor."""
    gkf = GroupKFold(n_splits=5)
    oof_pred = np.zeros(len(y_true))
    
    for tr, val in gkf.split(X_feat, y_res, groups=groups):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_feat[tr])
        X_val = scaler.transform(X_feat[val])
        
        mlp = MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=10.0, max_iter=150,
            random_state=42, early_stopping=True
        )
        mlp.fit(X_tr, y_res[tr])
        oof_pred[val] = mlp.predict(X_val)
        
    y_pred = y_s76 + oof_pred * shrinkage
    res = y_true - y_pred
    sse = float(np.sum(res ** 2))
    base_sse = float(np.sum((y_true - y_s76) ** 2))
    delta_sse = sse - base_sse
    r2 = 1.0 - (sse / sst)
    rmse = float(np.sqrt(np.mean(res ** 2)))
    mae = float(np.mean(np.abs(res)))
    pr, _ = pearsonr(y_true, y_pred) if np.std(y_pred) > 1e-8 else (0.0, 1.0)
    sr, _ = spearmanr(y_true, y_pred) if np.std(y_pred) > 1e-8 else (0.0, 1.0)
    
    # Complex wins/losses
    df_eval = pd.DataFrame({"complex_id": groups, "y_true": y_true, "y_base": y_s76, "y_pred": y_pred})
    grouped = df_eval.groupby("complex_id")
    wins, losses, ties = 0, 0, 0
    for _, grp in grouped:
        sb = np.sum((grp["y_true"] - grp["y_base"]) ** 2)
        sm = np.sum((grp["y_true"] - grp["y_pred"]) ** 2)
        if sm < sb - 1e-4:
            wins += 1
        elif sm > sb + 1e-4:
            losses += 1
        else:
            ties += 1
    pval = binomtest(wins, max(1, wins + losses), 0.5).pvalue if (wins + losses) > 0 else 1.0
    
    return {
        "sse": sse,
        "delta_sse": delta_sse,
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "pearson_r": float(pr),
        "spearman_rho": float(sr),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "p_value": float(pval)
    }

def main():
    print("=" * 80)
    print("STAGE 96 - STEP 14: STRONG NEGATIVE CONTROLS EXPERIMENT")
    print("=" * 80)
    
    df_s96 = pd.read_parquet("results/stage96/stage96_hydration_features.parquet")
    m_dev = (df_s96["cohort"] == "DEVELOPMENT").values
    df_dev = df_s96.loc[m_dev].copy().reset_index(drop=True)
    
    df_dev_mut = pd.read_parquet("results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet")
    y_true = df_dev_mut["y_true"].values
    y_s76 = df_dev_mut["y_stage76"].values
    res_s76 = y_true - y_s76
    groups = df_dev["complex_id"].values
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    
    # Feature columns
    coral_cols = [f"z_coral_{i}" for i in range(20)]
    inv_cols = [f"z_inv_{i}" for i in range(20)]
    mech_cols = [
        "aux_mech_base_readout", "aux_mech_phosphate_contact", "aux_mech_packing_cavity",
        "aux_mech_electrostatic", "aux_mech_structural_coupling", "aux_mech_steric_disruption"
    ]
    struct_cols = [
        "conf_stability_score", "conf_contact_preservation_ratio", "burial_frac",
        "base_proximity_score", "phosphate_proximity_score"
    ]
    
    # 0. Full Proposed Model (Stage 96 Aligned + Conformer + Mechanisms)
    X_proposed = df_dev[coral_cols + mech_cols + struct_cols].values
    m_prop = run_5fold_eval(X_proposed, res_s76, y_true, y_s76, groups, sst)
    m_prop["control_name"] = "Proposed Stage 96 (Full Aligned Multi-View)"
    m_prop["expected_behavior"] = "Best transferability & lowest SSE"
    
    # Control A: Coordinate Noise (add arbitrary Gaussian noise)
    rng = np.random.RandomState(42)
    X_ctrl_a = X_proposed.copy()
    X_ctrl_a[:, -5:] = rng.normal(0, 1.0, size=(len(X_proposed), 5)) # corrupt conformer/geometry features
    m_ctrl_a = run_5fold_eval(X_ctrl_a, res_s76, y_true, y_s76, groups, sst)
    m_ctrl_a["control_name"] = "Control A: Arbitrary Coordinate Noise"
    m_ctrl_a["expected_behavior"] = "No useful gain / degradation"
    
    # Control B: Wrong-Complex Conformers (permute conformer features across complexes)
    X_ctrl_b = X_proposed.copy()
    perm_idx = rng.permutation(len(X_proposed))
    X_ctrl_b[:, -5:] = X_ctrl_b[perm_idx, -5:]
    m_ctrl_b = run_5fold_eval(X_ctrl_b, res_s76, y_true, y_s76, groups, sst)
    m_ctrl_b["control_name"] = "Control B: Wrong-Complex Conformers"
    m_ctrl_b["expected_behavior"] = "Degradation from cross-complex mismatch"
    
    # Control C: Shuffled WT/MUT Pair
    X_ctrl_c = X_proposed.copy()
    perm_mut = rng.permutation(len(X_proposed))
    X_ctrl_c[:, :20] = X_ctrl_c[perm_mut, :20] # break mutation transition representation
    m_ctrl_c = run_5fold_eval(X_ctrl_c, res_s76, y_true, y_s76, groups, sst)
    m_ctrl_c["control_name"] = "Control C: Shuffled WT/MUT Pair"
    m_ctrl_c["expected_behavior"] = "Collapse of mutation law"
    
    # Control D: No Conformer Augmentation (raw crystal structure, static only)
    static_cols = [
        "z_delta_delta_volume", "z_delta_delta_charge", "z_delta_delta_sasa",
        "z_delta_delta_burial", "z_delta_delta_crowding", "burial_frac",
        "base_proximity_score", "phosphate_proximity_score"
    ]
    X_ctrl_d = df_dev[static_cols].values
    m_ctrl_d = run_5fold_eval(X_ctrl_d, res_s76, y_true, y_s76, groups, sst)
    m_ctrl_d["control_name"] = "Control D: No Conformer Augmentation"
    m_ctrl_d["expected_behavior"] = "Lower accuracy without ensemble coverage"
    
    # Control E: No Domain Alignment (unaligned representation)
    X_ctrl_e = df_dev[inv_cols + mech_cols + struct_cols].values
    m_ctrl_e = run_5fold_eval(X_ctrl_e, res_s76, y_true, y_s76, groups, sst)
    m_ctrl_e["control_name"] = "Control E: No Domain Alignment (Unaligned)"
    m_ctrl_e["expected_behavior"] = "Higher domain gap & weaker transfer"
    
    # Control F: No Mechanism Auxiliary Loss
    X_ctrl_f = df_dev[coral_cols + struct_cols].values
    m_ctrl_f = run_5fold_eval(X_ctrl_f, res_s76, y_true, y_s76, groups, sst)
    m_ctrl_f["control_name"] = "Control F: No Mechanism Auxiliary Loss"
    m_ctrl_f["expected_behavior"] = "Loss of biological interpretability"
    
    # Control G: Random Embedding
    X_ctrl_g = rng.normal(0, 1.0, size=(len(X_proposed), 20))
    m_ctrl_g = run_5fold_eval(X_ctrl_g, res_s76, y_true, y_s76, groups, sst)
    m_ctrl_g["control_name"] = "Control G: Pure Random Embedding"
    m_ctrl_g["expected_behavior"] = "Zero predictive value (capacity check)"
    
    controls = [m_prop, m_ctrl_a, m_ctrl_b, m_ctrl_c, m_ctrl_d, m_ctrl_e, m_ctrl_f, m_ctrl_g]
    
    print("\n[NEGATIVE CONTROLS EVALUATION SUMMARY]")
    for c in controls:
        print(f"  {c['control_name']:46s} | SSE: {c['sse']:9.4f} | Delta: {c['delta_sse']:+8.4f} | R2: {c['r2']:.6f} | W/L: {c['wins']:3d}/{c['losses']:3d}")
    
    df_controls = pd.DataFrame(controls)
    out_csv = "results/stage96/STAGE96_NEGATIVE_CONTROLS.csv"
    df_controls.to_csv(out_csv, index=False)
    print(f"\nNegative controls saved to: {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
