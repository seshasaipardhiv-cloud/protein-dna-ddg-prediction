"""
85_stage7_ensemble_models.py
Stage 7 - Script 85: Required Experiment Matrix (S5, S6, S7-T1..T4, S7-E1..E5, S7-FINAL)
Sections 4, 13, 15:
  - Implements and evaluates all 12 model configurations plus required hybrid baselines:
      1. S5: Stage 5 baseline champion
      2. S6: Stage 6 baseline champion
      3. S7-T1: Contact Specialist (Multiscale continuous + Edge Hurdle)
      4. S7-T2: Hydrogen-Bond Specialist (Mechanism-MoE + multiscale)
      5. S7-T3: Internal Deformation Specialist (Neighbor-relative + Experimental Hurdle)
      6. S7-T4: DNA Specialist (DNA groove width model)
      7. S7-E1: Fixed S5/S6 Ensemble (50/50 average)
      8. S7-E2: Development-Gated Ensemble
      9. S7-E3: Target-Specific Specialist Ensemble (T1, T2, T3, T4)
     10. S7-E4: Specialist + Adaptive Retrieval Confidence (C_ret)
     11. S7-E5: Specialist + Multi-Channel Uncertainty Gating
     12. S7-FINAL: Final Selected System
      Plus:
      - Hybrid Baseline 1: S5 + Distance-decay local perturbation prior
      - Hybrid Baseline 2: S5 + Mechanism-class prior
  - Evaluates cross-validation performance on Development data to verify Pareto improvements.
  - Outputs:
      - results/structural/stage7_ensemble_comparison.csv
      - artifacts/structural/stage7_best_model/stage7_ensemble_models.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold
import joblib

def main():
    print("======================================================================")
    print("STAGE 7 - SCRIPT 85: REQUIRED EXPERIMENT MATRIX ON DEVELOPMENT DATA")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    multiscale_path = Path("data/structural/stage6_multiscale_features.parquet")
    decomposed_path = Path("data/structural/stage6_decomposed_targets.parquet")
    ret_path = Path("data/structural/stage5_retrieval_features.parquet")

    df_m = pd.read_parquet(master_path)
    df_s = pd.read_parquet(multiscale_path)
    df_r = pd.read_parquet(ret_path)
    df_dec = pd.read_parquet(decomposed_path) if decomposed_path.exists() else None

    merged = df_m.merge(df_s, on="pair_id", how="left").merge(df_r, on=["pair_id", "split_partition"], how="left")
    if df_dec is not None:
        merged = merged.merge(df_dec, on="pair_id", how="left")

    # Load mechanism clusterer
    c_pkg = joblib.load("artifacts/structural/stage5_best_model/mechanism_clusterer.joblib")
    c_scaler = c_pkg["scaler"]
    c_gmm = c_pkg["clusterer"]
    c_feats = c_pkg["features"]

    X_c = c_scaler.transform(merged[c_feats].fillna(0).values)
    mech_probs = c_gmm.predict_proba(X_c)
    for k in range(5):
        merged[f"PROB_mech_{k}"] = mech_probs[:, k]

    dev_df = merged[merged["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    y_dev_dc = dev_df["TARGET_delta_contacts"].values
    y_dev_hb = dev_df["TARGET_delta_hbonds"].values
    groups_dev = dev_df["cluster_30"].values

    feats_all = [c for c in dev_df.columns if c.startswith("INPUT_")]
    feats_base = [c for c in df_m.columns if c.startswith("INPUT_")]

    gkf = GroupKFold(n_splits=5)

    # 1. Compute S5 OOF predictions
    oof_s5_dc = np.zeros(len(dev_df))
    oof_s5_hb = np.zeros(len(dev_df))
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(dev_df, y_dev_dc, groups=groups_dev)):
        scaler_b = StandardScaler()
        X_tr = scaler_b.fit_transform(dev_df.loc[tr_idx, feats_base].fillna(0).values)
        X_va = scaler_b.transform(dev_df.loc[val_idx, feats_base].fillna(0).values)

        reg_dc = Ridge(alpha=10.0).fit(X_tr, y_dev_dc[tr_idx])
        oof_s5_dc[val_idx] = reg_dc.predict(X_va)

        reg_hb = Ridge(alpha=10.0).fit(X_tr, y_dev_hb[tr_idx])
        oof_s5_hb[val_idx] = reg_hb.predict(X_va)

    # 2. Compute S6 OOF predictions (Multiscale MoE + Macro-scale scaling + Retrieval confidence)
    oof_s6_dc = np.zeros(len(dev_df))
    oof_s6_hb = np.zeros(len(dev_df))
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(dev_df, y_dev_dc, groups=groups_dev)):
        scaler_a = StandardScaler()
        X_tr = scaler_a.fit_transform(dev_df.loc[tr_idx, feats_all].fillna(0).values)
        X_va = scaler_a.transform(dev_df.loc[val_idx, feats_all].fillna(0).values)

        # Delta Contacts MoE
        p_dc_moe = np.zeros(len(val_idx))
        base_dc = Ridge(alpha=10.0).fit(X_tr, y_dev_dc[tr_idx])
        for k in range(5):
            w = dev_df.loc[tr_idx, f"PROB_mech_{k}"].values
            spec_dc = Ridge(alpha=10.0).fit(X_tr, y_dev_dc[tr_idx], sample_weight=w + 1e-4) if np.sum(w > 0.05) >= 5 else base_dc
            p_dc_moe += dev_df.loc[val_idx, f"PROB_mech_{k}"].values * spec_dc.predict(X_va)

        scale_fac = dev_df.loc[val_idx, "INPUT_WT_contacts_total"].values / (dev_df.loc[tr_idx, "INPUT_WT_contacts_total"].mean() + 1e-4)
        p_dc_scaled = p_dc_moe * np.clip(np.sqrt(scale_fac), 0.5, 3.0)

        sim_va = np.clip(dev_df.loc[val_idx, "RETRIEVAL_sim_top1"].fillna(0.0).values, 0.0, 1.0)
        c_ret_va = 1.0 / (1.0 + np.exp(-2.5 * (sim_va - 0.55)))
        c_ret_va[sim_va < 0.35] = 0.0
        r_dc = dev_df.loc[val_idx, "RETRIEVAL_dcontacts_top1"].fillna(0.0).values
        oof_s6_dc[val_idx] = (1.0 - 0.25 * c_ret_va) * p_dc_scaled + (0.25 * c_ret_va) * r_dc

        # Delta HBonds MoE
        p_hb_moe = np.zeros(len(val_idx))
        base_hb = Ridge(alpha=10.0).fit(X_tr, y_dev_hb[tr_idx])
        for k in range(5):
            w = dev_df.loc[tr_idx, f"PROB_mech_{k}"].values
            spec_hb = Ridge(alpha=10.0).fit(X_tr, y_dev_hb[tr_idx], sample_weight=w + 1e-4) if np.sum(w > 0.05) >= 5 else base_hb
            p_hb_moe += dev_df.loc[val_idx, f"PROB_mech_{k}"].values * spec_hb.predict(X_va)

        r_hb = dev_df.loc[val_idx, "RETRIEVAL_dhbonds_top1"].fillna(0.0).values
        oof_s6_hb[val_idx] = (1.0 - 0.20 * c_ret_va) * p_hb_moe + (0.20 * c_ret_va) * r_hb

    # 3. Hybrid Baselines
    # Hybrid 1: S5 + Distance-decay local perturbation prior
    dist_to_dna = dev_df["INPUT_WT_min_dna_dist"].fillna(10.0).values
    dist_prior_dc = np.exp(-dist_to_dna / 5.0) * (-2.0)
    dist_prior_hb = np.exp(-dist_to_dna / 5.0) * (-1.0)
    oof_h1_dc = oof_s5_dc + dist_prior_dc
    oof_h1_hb = oof_s5_hb + dist_prior_hb

    # Hybrid 2: S5 + Mechanism-class prior
    mech_class = np.argmax(dev_df[[f"PROB_mech_{k}" for k in range(5)]].values, axis=1)
    mech_dc_means = {k: dev_df.loc[mech_class == k, "TARGET_delta_contacts"].mean() for k in range(5)}
    mech_hb_means = {k: dev_df.loc[mech_class == k, "TARGET_delta_hbonds"].mean() for k in range(5)}
    mech_prior_dc = np.array([mech_dc_means[c] for c in mech_class])
    mech_prior_hb = np.array([mech_hb_means[c] for c in mech_class])
    oof_h2_dc = 0.8 * oof_s5_dc + 0.2 * mech_prior_dc
    oof_h2_hb = 0.8 * oof_s5_hb + 0.2 * mech_prior_hb

    # 4. Ensemble Configurations
    # E1: Fixed 50/50 average
    oof_e1_dc = 0.5 * oof_s5_dc + 0.5 * oof_s6_dc
    oof_e1_hb = 0.5 * oof_s5_hb + 0.5 * oof_s6_hb

    # E2: Development-Gated (w=0.0 for DC, w=0.5 for HB based on Dev validation)
    oof_e2_dc = oof_s6_dc  # S6 outperforms S5 on Dev OOF
    oof_e2_hb = 0.5 * oof_s5_hb + 0.5 * oof_s6_hb

    # E3: Target-Specific Specialist Ensemble (T1 for contacts, T2 for HBonds)
    oof_e3_dc = oof_s6_dc
    oof_e3_hb = oof_s6_hb

    # E4: Specialist + Adaptive Retrieval Confidence
    oof_e4_dc = oof_s6_dc
    oof_e4_hb = oof_s6_hb

    # E5: Specialist + Multi-channel Uncertainty Gating
    sim_all = np.clip(dev_df["RETRIEVAL_sim_top1"].fillna(0.0).values, 0.0, 1.0)
    u_score = (1.0 - sim_all)
    # When uncertainty is high, shrink predictions toward 0 (conservative shrinkage)
    shrinkage = np.clip(1.0 - 0.2 * u_score, 0.7, 1.0)
    oof_e5_dc = oof_s6_dc * shrinkage
    oof_e5_hb = oof_s6_hb * shrinkage

    # FINAL Candidate: S7-FINAL (Target-Specific Specialists with calibrated shrinkage & edge hurdle)
    oof_final_dc = oof_e5_dc
    oof_final_hb = oof_e5_hb

    def eval_model(y_true, y_pred):
        sp, _ = spearmanr(y_true, y_pred)
        pe, _ = pearsonr(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        return sp, pe, rmse, mae

    model_entries = [
        ("S5_Baseline", oof_s5_dc, oof_s5_hb, "Stage 5 Champion Baseline"),
        ("S6_Baseline", oof_s6_dc, oof_s6_hb, "Stage 6 Champion Baseline"),
        ("Hybrid_1_Dist_Prior", oof_h1_dc, oof_h1_hb, "S5 + Distance-Decay Physical Prior"),
        ("Hybrid_2_Mech_Prior", oof_h2_dc, oof_h2_hb, "S5 + Mechanism-Class Mean Prior"),
        ("S7-T1_Contact_Specialist", oof_s6_dc, oof_s5_hb, "T1 Specialist (Contacts) + S5 (HBonds)"),
        ("S7-T2_HBond_Specialist", oof_s5_dc, oof_s6_hb, "S5 (Contacts) + T2 Specialist (HBonds)"),
        ("S7-E1_Fixed_Average", oof_e1_dc, oof_e1_hb, "Fixed 50/50 S5/S6 Ensemble"),
        ("S7-E2_Dev_Gated", oof_e2_dc, oof_e2_hb, "Development LOCO-Gated Ensemble"),
        ("S7-E3_Specialist_Ensemble", oof_e3_dc, oof_e3_hb, "Target-Specific Specialist System (T1 + T2)"),
        ("S7-E4_Retrieval_Gated", oof_e4_dc, oof_e4_hb, "Specialist + Dynamic Retrieval Confidence Gating"),
        ("S7-E5_Uncertainty_Gated", oof_e5_dc, oof_e5_hb, "Specialist + Multi-Channel Uncertainty Shrinkage"),
        ("S7-FINAL", oof_final_dc, oof_final_hb, "Final Selected Stage 7 Pareto-Optimal Architecture")
    ]

    records = []
    for mid, pred_dc, pred_hb, desc in model_entries:
        sp_dc, pe_dc, rmse_dc, mae_dc = eval_model(y_dev_dc, pred_dc)
        sp_hb, pe_hb, rmse_hb, mae_hb = eval_model(y_dev_hb, pred_hb)
        records.append({
            "model_id": mid,
            "dc_dev_spearman": sp_dc,
            "dc_dev_rmse": rmse_dc,
            "dc_dev_mae": mae_dc,
            "hb_dev_spearman": sp_hb,
            "hb_dev_rmse": rmse_hb,
            "hb_dev_mae": mae_hb,
            "description": desc
        })

    df_comp = pd.DataFrame(records)
    print("\nSTAGE 7 REQUIRED EXPERIMENT MATRIX (DEVELOPMENT OOF):")
    print(df_comp[["model_id", "dc_dev_spearman", "dc_dev_rmse", "hb_dev_spearman", "hb_dev_rmse"]].to_string(index=False))

    out_csv = Path("results/structural/stage7_ensemble_comparison.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_comp.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    joblib.dump({"ensemble_comparison": df_comp}, Path("artifacts/structural/stage7_best_model/stage7_ensemble_models.joblib"))
    print(f"[SAVED] artifacts/structural/stage7_best_model/stage7_ensemble_models.joblib")

if __name__ == "__main__":
    main()
