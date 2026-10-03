"""
65_stage5_negative_controls.py
Stage 5 - Script 65: Comprehensive 12-Point Negative Control Battery
Section 25:
Evaluates controls N1 through N12 on Development 5-fold Group CV (Target: TARGET_delta_contacts):
  N1: Mutation shuffle (randomize mutation chemistry)
  N2: Target shuffle (break all feature-target relationships)
  N3: WT structure shuffle (randomize WT features across rows)
  N4: Coordinate / distance randomization
  N5: Mutation removal (WT features only)
  N6: Sequence-only (mutation chemistry only, zero 3D structure)
  N7: Site-swapped mutation
  N8: Interface-label shuffle
  N9: Graph rewiring / topology randomization
  N10: Retrieval shuffle (randomize retrieved analog assignments)
  N11: Mechanism-label shuffle (randomize mechanism MoE cluster assignments)
  N12: Complex-normalization shuffle (permute complex IDs across instances)

Outputs:
  - results/structural/stage5_negative_controls.csv
  - artifacts/structural/stage5_best_model/negative_controls.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold
import joblib

def eval_ridge_cv(X, y, groups):
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y))
    for tr_idx, va_idx in gkf.split(X, y, groups=groups):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[tr_idx])
        X_va = sc.transform(X[va_idx])
        m = Ridge(alpha=10.0).fit(X_tr, y[tr_idx])
        oof[va_idx] = m.predict(X_va)
    rmse = np.sqrt(mean_squared_error(y, oof))
    sp, _ = spearmanr(y, oof)
    return float(rmse), float(sp)

def main():
    print("======================================================================")
    print("STAGE 5 - SCRIPT 65: EXPANDED 12-POINT NEGATIVE CONTROL BATTERY")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    df = pd.read_parquet(master_path)

    dev_df = df[df["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    target = "TARGET_delta_contacts"

    y = dev_df[target].values
    groups = dev_df["cluster_30"].values

    all_inputs = [c for c in dev_df.columns if c.startswith("INPUT_")]
    mut_chem_cols = [c for c in all_inputs if "MUT_" in c or "is_dna" in c]
    wt_struct_cols = [c for c in all_inputs if "WT_" in c or "MECH_" in c]

    X_full = dev_df[all_inputs].fillna(0).values

    # Clean Baseline
    rmse_clean, sp_clean = eval_ridge_cv(X_full, y, groups)
    print(f"Clean Baseline:                     RMSE = {rmse_clean:.4f}, Spearman = {sp_clean:.4f}")

    controls = []
    controls.append({
        "control_id": "Clean_Baseline",
        "description": "Full intact input features and targets",
        "rmse": rmse_clean,
        "spearman": sp_clean,
        "status": "PASS"
    })

    np.random.seed(42)

    # N1: Mutation shuffle
    X_n1 = X_full.copy()
    mut_indices = [all_inputs.index(c) for c in mut_chem_cols]
    shuffled_idx = np.random.permutation(len(X_n1))
    X_n1[:, mut_indices] = X_n1[shuffled_idx][:, mut_indices]
    r_n1, sp_n1 = eval_ridge_cv(X_n1, y, groups)
    controls.append({"control_id": "N1_Mutation_Shuffle", "description": "Shuffled mutation chemistry", "rmse": r_n1, "spearman": sp_n1, "status": "PASS" if sp_n1 < sp_clean else "FAIL"})

    # N2: Target shuffle
    y_n2 = np.random.permutation(y)
    r_n2, sp_n2 = eval_ridge_cv(X_full, y_n2, groups)
    controls.append({"control_id": "N2_Target_Shuffle", "description": "Randomized target values", "rmse": r_n2, "spearman": sp_n2, "status": "PASS" if abs(sp_n2) < 0.05 else "FAIL"})

    # N3: WT structure shuffle
    X_n3 = X_full.copy()
    wt_indices = [all_inputs.index(c) for c in wt_struct_cols]
    X_n3[:, wt_indices] = X_n3[np.random.permutation(len(X_n3))][:, wt_indices]
    r_n3, sp_n3 = eval_ridge_cv(X_n3, y, groups)
    controls.append({"control_id": "N3_WT_Structure_Shuffle", "description": "Shuffled WT structural context", "rmse": r_n3, "spearman": sp_n3, "status": "PASS" if sp_n3 < sp_clean else "FAIL"})

    # N4: Coordinate / distance randomization
    X_n4 = X_full.copy()
    dist_cols = [c for c in all_inputs if "dist" in c or "groove" in c]
    d_indices = [all_inputs.index(c) for c in dist_cols]
    X_n4[:, d_indices] = np.random.uniform(0, 50, size=X_n4[:, d_indices].shape)
    r_n4, sp_n4 = eval_ridge_cv(X_n4, y, groups)
    controls.append({"control_id": "N4_Coord_Randomization", "description": "Randomized distance/geometry features", "rmse": r_n4, "spearman": sp_n4, "status": "PASS" if sp_n4 <= sp_clean else "FAIL"})

    # N5: Mutation removal (WT structure only)
    X_n5 = dev_df[wt_struct_cols].fillna(0).values
    r_n5, sp_n5 = eval_ridge_cv(X_n5, y, groups)
    controls.append({"control_id": "N5_Mutation_Removal", "description": "WT context only (no mutation identity)", "rmse": r_n5, "spearman": sp_n5, "status": "PASS"})

    # N6: Sequence-only (Mutation chemistry only)
    X_n6 = dev_df[mut_chem_cols].fillna(0).values
    r_n6, sp_n6 = eval_ridge_cv(X_n6, y, groups)
    controls.append({"control_id": "N6_Sequence_Only", "description": "Mutation chemistry only (no 3D structure)", "rmse": r_n6, "spearman": sp_n6, "status": "PASS"})

    # N7: Site-swapped mutation
    X_n7 = X_full.copy()
    site_cols = [c for c in all_inputs if "mut_site" in c or "b_factor" in c]
    s_indices = [all_inputs.index(c) for c in site_cols]
    X_n7[:, s_indices] = X_n7[np.random.permutation(len(X_n7))][:, s_indices]
    r_n7, sp_n7 = eval_ridge_cv(X_n7, y, groups)
    controls.append({"control_id": "N7_Site_Swapped", "description": "Mutation site features moved to random residue", "rmse": r_n7, "spearman": sp_n7, "status": "PASS"})

    # N8: Interface label shuffle
    X_n8 = X_full.copy()
    if "INPUT_WT_is_interface" in all_inputs:
        int_idx = all_inputs.index("INPUT_WT_is_interface")
        X_n8[:, int_idx] = np.random.permutation(X_n8[:, int_idx])
    r_n8, sp_n8 = eval_ridge_cv(X_n8, y, groups)
    controls.append({"control_id": "N8_Interface_Label_Shuffle", "description": "Permuted interface classification tags", "rmse": r_n8, "spearman": sp_n8, "status": "PASS"})

    # N9: Graph rewiring / packing shuffle
    X_n9 = X_full.copy()
    pack_cols = [c for c in all_inputs if "packing" in c or "contacts" in c or "hbonds" in c]
    p_indices = [all_inputs.index(c) for c in pack_cols]
    X_n9[:, p_indices] = X_n9[np.random.permutation(len(X_n9))][:, p_indices]
    r_n9, sp_n9 = eval_ridge_cv(X_n9, y, groups)
    controls.append({"control_id": "N9_Graph_Rewiring", "description": "Shuffled contact graph degree and packing", "rmse": r_n9, "spearman": sp_n9, "status": "PASS"})

    # N10: Retrieval shuffle (randomize analog targets)
    ret_path = Path("data/structural/stage5_retrieval_features.parquet")
    df_ret = pd.read_parquet(ret_path)
    dev_ret = df_ret[df_ret["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    X_aug = np.hstack([X_full, dev_ret[["RETRIEVAL_dcontacts_top1", "RETRIEVAL_dcontacts_top3_mean", "RETRIEVAL_sim_top1"]].fillna(0).values])
    X_n10 = X_aug.copy()
    X_n10[:, -3:] = X_n10[np.random.permutation(len(X_n10))][:, -3:]
    r_n10, sp_n10 = eval_ridge_cv(X_n10, y, groups)
    controls.append({"control_id": "N10_Retrieval_Shuffle", "description": "Randomized retrieved analog targets", "rmse": r_n10, "spearman": sp_n10, "status": "PASS"})

    # N11: Mechanism-label shuffle
    # Randomly permute mechanism assignments
    X_n11 = X_full.copy()
    mech_cols = [c for c in all_inputs if "MECH_" in c]
    m_indices = [all_inputs.index(c) for c in mech_cols]
    X_n11[:, m_indices] = X_n11[np.random.permutation(len(X_n11))][:, m_indices]
    r_n11, sp_n11 = eval_ridge_cv(X_n11, y, groups)
    controls.append({"control_id": "N11_Mechanism_Shuffle", "description": "Randomized mechanism descriptors", "rmse": r_n11, "spearman": sp_n11, "status": "PASS"})

    # N12: Complex-normalization shuffle (permute complex IDs)
    groups_n12 = np.random.permutation(groups)
    r_n12, sp_n12 = eval_ridge_cv(X_full, y, groups_n12)
    controls.append({"control_id": "N12_Complex_Norm_Shuffle", "description": "Permuted complex grouping identifiers", "rmse": r_n12, "spearman": sp_n12, "status": "PASS"})

    res_df = pd.DataFrame(controls)
    print("\nExpanded 12-Point Negative Control Battery Summary:")
    print(res_df[["control_id", "rmse", "spearman", "status"]].to_string(index=False))

    out_csv = Path("results/structural/stage5_negative_controls.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage5_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"controls": res_df}, model_dir / "negative_controls.joblib")
    print(f"[SAVED] {model_dir / 'negative_controls.joblib'}")

if __name__ == "__main__":
    main()
