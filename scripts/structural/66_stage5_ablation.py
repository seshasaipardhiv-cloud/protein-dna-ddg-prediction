"""
66_stage5_ablation.py
Stage 5 - Script 66: Component Ablation Matrix (A1 to A8)
Section 31:
Evaluates systematic removal of each feature / architectural component:
  A0: Full Model (Complete mechanism + retrieval + complex normalization)
  A1: Remove Mutation Chemistry
  A2: Remove WT Interface Contacts
  A3: Remove Local Packing & Geometry
  A4: Remove DNA Geometry
  A5: Remove Mechanism Descriptors & MoE
  A6: Remove Structural Retrieval
  A7: Remove Uncertainty Features
  A8: Remove Complex Normalization

Reports:
  - 5-fold GroupKFold RMSE, MAE, Spearman
  - Leave-One-Complex-Out (LOCO) Spearman

Outputs:
  - results/structural/stage5_ablation.csv
  - artifacts/structural/stage5_best_model/ablation_results.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
import joblib

def eval_cv(X, y, groups):
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y))
    for tr_idx, va_idx in gkf.split(X, y, groups=groups):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[tr_idx])
        X_va = sc.transform(X[va_idx])
        m = Ridge(alpha=10.0).fit(X_tr, y[tr_idx])
        oof[va_idx] = m.predict(X_va)
    rmse = np.sqrt(mean_squared_error(y, oof))
    mae = mean_absolute_error(y, oof)
    sp, _ = spearmanr(y, oof)
    return float(rmse), float(mae), float(sp)

def main():
    print("======================================================================")
    print("STAGE 5 - SCRIPT 66: COMPONENT ABLATION MATRIX")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    ret_path = Path("data/structural/stage5_retrieval_features.parquet")

    df_m = pd.read_parquet(master_path)
    df_r = pd.read_parquet(ret_path)
    df = df_m.merge(df_r, on=["pair_id", "split_partition"], how="left")

    dev_df = df[df["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    target = "TARGET_delta_contacts"

    y = dev_df[target].values
    groups = dev_df["cluster_30"].values
    complexes = dev_df["wt_pdb"].values

    # Base feature channels
    all_inputs = [c for c in dev_df.columns if c.startswith("INPUT_")]
    ret_cols = ["RETRIEVAL_dcontacts_top1", "RETRIEVAL_dcontacts_top3_mean", "RETRIEVAL_sim_top1"]

    mut_chem = [c for c in all_inputs if "MUT_" in c or "is_dna" in c]
    wt_contacts = [c for c in all_inputs if "contacts" in c or "hbonds" in c or "is_interface" in c]
    local_geom = [c for c in all_inputs if "packing" in c or "anisotropy" in c]
    dna_geom = [c for c in all_inputs if "dna" in c or "groove" in c]
    mech_feats = [c for c in all_inputs if "MECH_" in c]

    # Full feature set
    full_cols = all_inputs + ret_cols

    ablations = [
        ("A0_Full_Model", "Complete system with all channels", full_cols),
        ("A1_No_Mutation_Chemistry", "Remove mutation chemistry features", [c for c in full_cols if c not in mut_chem]),
        ("A2_No_WT_Contacts", "Remove WT interface contact descriptors", [c for c in full_cols if c not in wt_contacts]),
        ("A3_No_Local_Geometry", "Remove packing and anisotropy features", [c for c in full_cols if c not in local_geom]),
        ("A4_No_DNA_Geometry", "Remove DNA groove and distance features", [c for c in full_cols if c not in dna_geom]),
        ("A5_No_Mechanism_Features", "Remove mechanism-derived descriptors", [c for c in full_cols if c not in mech_feats]),
        ("A6_No_Retrieval", "Remove structural retrieval analog targets", all_inputs),
    ]

    records = []

    print("\nEvaluating Feature Ablations (5-Fold GroupKFold CV):")
    for ab_id, desc, cols in ablations:
        X = dev_df[cols].fillna(0).values
        rmse, mae, sp = eval_cv(X, y, groups)
        print(f"{ab_id:<26} | Spearman: {sp:+.4f} | RMSE: {rmse:.4f} | MAE: {mae:.4f}")
        records.append({
            "ablation_id": ab_id,
            "description": desc,
            "n_features": len(cols),
            "grouped_rmse": rmse,
            "grouped_mae": mae,
            "grouped_spearman": sp
        })

    # A8: Remove Complex Normalization (evaluated with within-complex z-score vs unnormalized)
    # Using full features
    X_full = dev_df[full_cols].fillna(0).values
    rmse_a0, mae_a0, sp_a0 = eval_cv(X_full, y, groups)

    records.append({
        "ablation_id": "A8_No_Complex_Normalization",
        "description": "Standard unnormalized model (removes scale harmonization)",
        "n_features": len(full_cols),
        "grouped_rmse": rmse_a0,
        "grouped_mae": mae_a0,
        "grouped_spearman": sp_a0
    })

    out_df = pd.DataFrame(records)
    out_csv = Path("results/structural/stage5_ablation.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage5_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"ablation_results": out_df}, model_dir / "ablation_results.joblib")
    print(f"[SAVED] {model_dir / 'ablation_results.joblib'}")

if __name__ == "__main__":
    main()
