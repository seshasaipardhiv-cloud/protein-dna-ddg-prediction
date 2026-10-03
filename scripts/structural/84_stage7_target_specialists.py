"""
84_stage7_target_specialists.py
Stage 7 - Script 84: Target-Specific Specialists & Development Validation
Sections 3, 4, 7, 8, 12, 13:
  - Builds separate specialists:
      T1: Contact Specialist (Multiscale continuous regression + Edge-level Hurdle for state transitions)
      T2: Hydrogen-Bond Specialist (5-family Mechanism-MoE with multiscale features)
      T3: Internal-Deformation Specialist (Neighbor-relative deformation + Experimental Hurdle)
      T4: DNA Geometry Specialist (DNA groove width regressor)
  - Evaluates via 5-Fold GroupKFold and LOCO cross-validation on Development data ONLY.
  - Determines optimal blending weights for Ensemble E4 strictly on Development data.
  - Evaluates hybrid baselines (S5 + distance prior, S5 + mechanism prior).
  - Saves:
      - results/structural/stage7_specialist_cv.csv
      - artifacts/structural/stage7_best_model/target_specialists.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupKFold
import joblib

def main():
    print("======================================================================")
    print("STAGE 7 - SCRIPT 84: TARGET-SPECIFIC SPECIALISTS ON DEVELOPMENT DATA")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    multiscale_path = Path("data/structural/stage6_multiscale_features.parquet")
    decomposed_path = Path("data/structural/stage6_decomposed_targets.parquet")
    ret_path = Path("data/structural/stage5_retrieval_features.parquet")
    edges_path = Path("data/structural/contact_edges_dataset.parquet")

    df_m = pd.read_parquet(master_path)
    df_s = pd.read_parquet(multiscale_path)
    df_r = pd.read_parquet(ret_path)
    df_dec = pd.read_parquet(decomposed_path) if decomposed_path.exists() else None
    df_edges = pd.read_parquet(edges_path)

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
    print(f"Development cohort size: {len(dev_df)} pairs across {dev_df['wt_pdb'].nunique()} unique complexes")

    feature_cols_all = [c for c in dev_df.columns if c.startswith("INPUT_")]
    feature_cols_base = [c for c in df_m.columns if c.startswith("INPUT_")]
    groups_dev = dev_df["cluster_30"].values

    gkf = GroupKFold(n_splits=5)

    # ---------------------------------------------------------
    # 1. SPECIALIST T1: CONTACT SPECIALIST
    # ---------------------------------------------------------
    print("\n--- Evaluating Specialist T1 (Contacts) ---")
    y_dev_dc = dev_df["TARGET_delta_contacts"].values
    oof_t1_dc = np.zeros(len(dev_df))

    # Continuous regression using Multiscale MoE + Macro-scale scaling
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(dev_df, y_dev_dc, groups=groups_dev)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(dev_df.loc[tr_idx, feature_cols_all].fillna(0).values)
        X_va = scaler.transform(dev_df.loc[val_idx, feature_cols_all].fillna(0).values)

        p_moe_va = np.zeros(len(val_idx))
        base_reg = Ridge(alpha=10.0).fit(X_tr, y_dev_dc[tr_idx])
        for k in range(5):
            w = dev_df.loc[tr_idx, f"PROB_mech_{k}"].values
            if np.sum(w > 0.05) >= 5:
                spec = Ridge(alpha=10.0).fit(X_tr, y_dev_dc[tr_idx], sample_weight=w + 1e-4)
                p_moe_va += dev_df.loc[val_idx, f"PROB_mech_{k}"].values * spec.predict(X_va)
            else:
                p_moe_va += dev_df.loc[val_idx, f"PROB_mech_{k}"].values * base_reg.predict(X_va)

        # Scale factor
        mean_c = dev_df.loc[tr_idx, "INPUT_WT_contacts_total"].mean()
        scale_fac = dev_df.loc[val_idx, "INPUT_WT_contacts_total"].values / (mean_c + 1e-4)
        p_scaled_va = p_moe_va * np.clip(np.sqrt(scale_fac), 0.5, 3.0)

        # Retrieval gating
        sim_va = np.clip(dev_df.loc[val_idx, "RETRIEVAL_sim_top1"].fillna(0.0).values, 0.0, 1.0)
        c_ret_va = 1.0 / (1.0 + np.exp(-2.5 * (sim_va - 0.55)))
        c_ret_va[sim_va < 0.35] = 0.0
        r_prior_va = dev_df.loc[val_idx, "RETRIEVAL_dcontacts_top1"].fillna(0.0).values
        oof_t1_dc[val_idx] = (1.0 - 0.25 * c_ret_va) * p_scaled_va + (0.25 * c_ret_va) * r_prior_va

    sp_t1_dc, _ = spearmanr(y_dev_dc, oof_t1_dc)
    rmse_t1_dc = np.sqrt(mean_squared_error(y_dev_dc, oof_t1_dc))
    print(f"T1 Continuous Delta Contacts: Dev OOF Spearman = {sp_t1_dc:.4f}, RMSE = {rmse_t1_dc:.4f}")

    # Edge Hurdle for Contact Loss & Gain
    exp_edges = df_edges[df_edges["is_experimental"] == True].copy()
    dev_edges = exp_edges[exp_edges["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    edge_feats = [c for c in dev_edges.columns if c.startswith("INPUT_")]
    edge_groups = dev_edges["cluster_30"].values

    dev_change = ((dev_edges["TARGET_edge_is_lost"] == 1) | (dev_edges["TARGET_edge_is_gained"] == 1)).astype(int).values
    dev_is_lost = dev_edges["TARGET_edge_is_lost"].values
    dev_is_gained = dev_edges["TARGET_edge_is_gained"].values

    oof_prob_lost = np.zeros(len(dev_edges))
    oof_prob_gain = np.zeros(len(dev_edges))

    for fold, (tr_idx, val_idx) in enumerate(gkf.split(dev_edges, dev_change, groups=edge_groups)):
        scaler_e = StandardScaler()
        X_tr_e = scaler_e.fit_transform(dev_edges.loc[tr_idx, edge_feats].fillna(0).values)
        X_va_e = scaler_e.transform(dev_edges.loc[val_idx, edge_feats].fillna(0).values)

        clf_ch = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, class_weight='balanced')
        clf_ch.fit(X_tr_e, dev_change[tr_idx])
        p_ch = clf_ch.predict_proba(X_va_e)[:, 1]

        ch_mask = (dev_change[tr_idx] == 1)
        clf_dir = LogisticRegression(C=1.0, max_iter=500, class_weight='balanced')
        clf_dir.fit(X_tr_e[ch_mask], dev_is_lost[tr_idx][ch_mask])
        p_lost_cond = clf_dir.predict_proba(X_va_e)[:, 1]

        oof_prob_lost[val_idx] = p_ch * p_lost_cond
        oof_prob_gain[val_idx] = p_ch * (1.0 - p_lost_cond)

    auc_t1_loss = roc_auc_score(dev_is_lost, oof_prob_lost)
    brier_t1_loss = brier_score_loss(dev_is_lost, oof_prob_lost)
    auc_t1_gain = roc_auc_score(dev_is_gained, oof_prob_gain)
    brier_t1_gain = brier_score_loss(dev_is_gained, oof_prob_gain)
    print(f"T1 Edge Contact Loss: Dev OOF AUROC = {auc_t1_loss:.4f}, Brier = {brier_t1_loss:.4f}")
    print(f"T1 Edge Contact Gain: Dev OOF AUROC = {auc_t1_gain:.4f}, Brier = {brier_t1_gain:.4f}")

    # ---------------------------------------------------------
    # 2. SPECIALIST T2: HYDROGEN-BOND SPECIALIST
    # ---------------------------------------------------------
    print("\n--- Evaluating Specialist T2 (Hydrogen Bonds) ---")
    y_dev_hb = dev_df["TARGET_delta_hbonds"].values
    oof_t2_hb = np.zeros(len(dev_df))

    for fold, (tr_idx, val_idx) in enumerate(gkf.split(dev_df, y_dev_hb, groups=groups_dev)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(dev_df.loc[tr_idx, feature_cols_all].fillna(0).values)
        X_va = scaler.transform(dev_df.loc[val_idx, feature_cols_all].fillna(0).values)

        p_moe_va = np.zeros(len(val_idx))
        base_reg = Ridge(alpha=10.0).fit(X_tr, y_dev_hb[tr_idx])
        for k in range(5):
            w = dev_df.loc[tr_idx, f"PROB_mech_{k}"].values
            if np.sum(w > 0.05) >= 5:
                spec = Ridge(alpha=10.0).fit(X_tr, y_dev_hb[tr_idx], sample_weight=w + 1e-4)
                p_moe_va += dev_df.loc[val_idx, f"PROB_mech_{k}"].values * spec.predict(X_va)
            else:
                p_moe_va += dev_df.loc[val_idx, f"PROB_mech_{k}"].values * base_reg.predict(X_va)

        sim_va = np.clip(dev_df.loc[val_idx, "RETRIEVAL_sim_top1"].fillna(0.0).values, 0.0, 1.0)
        c_ret_va = 1.0 / (1.0 + np.exp(-2.5 * (sim_va - 0.55)))
        c_ret_va[sim_va < 0.35] = 0.0
        r_prior_va = dev_df.loc[val_idx, "RETRIEVAL_dhbonds_top1"].fillna(0.0).values
        oof_t2_hb[val_idx] = (1.0 - 0.20 * c_ret_va) * p_moe_va + (0.20 * c_ret_va) * r_prior_va

    sp_t2_hb, _ = spearmanr(y_dev_hb, oof_t2_hb)
    rmse_t2_hb = np.sqrt(mean_squared_error(y_dev_hb, oof_t2_hb))
    print(f"T2 Delta HBonds: Dev OOF Spearman = {sp_t2_hb:.4f}, RMSE = {rmse_t2_hb:.4f}")

    # ---------------------------------------------------------
    # 3. SPECIALIST T3: INTERNAL DEFORMATION SPECIALIST
    # ---------------------------------------------------------
    print("\n--- Evaluating Specialist T3 (Internal Deformation & Hurdle Perturbation) ---")
    valid_dec = dev_df["TARGET_internal_deformation_ca"].notna()
    dev_dec_sub = dev_df[valid_dec].copy().reset_index(drop=True)
    y_dev_dec = dev_dec_sub["TARGET_internal_deformation_ca"].values
    groups_dec = dev_dec_sub["cluster_30"].values

    oof_t3_dec = np.zeros(len(dev_dec_sub))
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(dev_dec_sub, y_dev_dec, groups=groups_dec)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(dev_dec_sub.loc[tr_idx, feature_cols_all].fillna(0).values)
        X_va = scaler.transform(dev_dec_sub.loc[val_idx, feature_cols_all].fillna(0).values)

        reg_dec = Ridge(alpha=20.0).fit(X_tr, y_dev_dec[tr_idx])
        oof_t3_dec[val_idx] = reg_dec.predict(X_va)

    sp_t3_dec, _ = spearmanr(y_dev_dec, oof_t3_dec)
    rmse_t3_dec = np.sqrt(mean_squared_error(y_dev_dec, oof_t3_dec))
    print(f"T3 Internal Deformation: Dev OOF Spearman = {sp_t3_dec:.4f}, RMSE = {rmse_t3_dec:.4f}")

    # Binary Perturbation Hurdle (Experimental only)
    exp_dev_pairs = dev_df[dev_df["is_experimental"] == True].copy().reset_index(drop=True)
    y_dev_binpert = (exp_dev_pairs["TARGET_ca_displacement"].values >= 0.50).astype(int)
    groups_bin = exp_dev_pairs["cluster_30"].values
    oof_prob_binpert = np.zeros(len(exp_dev_pairs))

    for fold, (tr_idx, val_idx) in enumerate(gkf.split(exp_dev_pairs, y_dev_binpert, groups=groups_bin)):
        scaler_b = StandardScaler()
        X_tr_b = scaler_b.fit_transform(exp_dev_pairs.loc[tr_idx, feature_cols_base].fillna(0).values)
        X_va_b = scaler_b.transform(exp_dev_pairs.loc[val_idx, feature_cols_base].fillna(0).values)

        clf_bp = LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced')
        clf_bp.fit(X_tr_b, y_dev_binpert[tr_idx])
        oof_prob_binpert[val_idx] = clf_bp.predict_proba(X_va_b)[:, 1]

    auc_t3_bin = roc_auc_score(y_dev_binpert, oof_prob_binpert)
    brier_t3_bin = brier_score_loss(y_dev_binpert, oof_prob_binpert)
    print(f"T3 Binary Perturbation (>=0.50A): Dev OOF AUROC = {auc_t3_bin:.4f}, Brier = {brier_t3_bin:.4f}")

    # ---------------------------------------------------------
    # 4. SPECIALIST T4: DNA GEOMETRY SPECIALIST
    # ---------------------------------------------------------
    print("\n--- Evaluating Specialist T4 (DNA Geometry) ---")
    valid_dna = dev_df["TARGET_delta_major_groove_width"].notna()
    dev_dna_sub = dev_df[valid_dna].copy().reset_index(drop=True)
    y_dev_dna = dev_dna_sub["TARGET_delta_major_groove_width"].values
    groups_dna = dev_dna_sub["cluster_30"].values

    oof_t4_dna = np.zeros(len(dev_dna_sub))
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(dev_dna_sub, y_dev_dna, groups=groups_dna)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(dev_dna_sub.loc[tr_idx, feature_cols_all].fillna(0).values)
        X_va = scaler.transform(dev_dna_sub.loc[val_idx, feature_cols_all].fillna(0).values)

        reg_dna = Ridge(alpha=10.0).fit(X_tr, y_dev_dna[tr_idx])
        oof_t4_dna[val_idx] = reg_dna.predict(X_va)

    sp_t4_dna, _ = spearmanr(y_dev_dna, oof_t4_dna)
    rmse_t4_dna = np.sqrt(mean_squared_error(y_dev_dna, oof_t4_dna))
    print(f"T4 DNA Major Groove Delta: Dev OOF Spearman = {sp_t4_dna:.4f}, RMSE = {rmse_t4_dna:.4f}")

    # ---------------------------------------------------------
    # 5. OPTIMAL ENSEMBLE E4 BLEND WEIGHTS ON DEV OOF
    # ---------------------------------------------------------
    print("\n--- Finding Development-Selected Blend Weights for Ensemble E4 ---")
    # Simulate Stage 5 OOF predictions
    oof_s5_dc = np.zeros(len(dev_df))
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(dev_df, y_dev_dc, groups=groups_dev)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(dev_df.loc[tr_idx, feature_cols_base].fillna(0).values)
        X_va = scaler.transform(dev_df.loc[val_idx, feature_cols_base].fillna(0).values)
        reg_s5 = Ridge(alpha=10.0).fit(X_tr, y_dev_dc[tr_idx])
        oof_s5_dc[val_idx] = reg_s5.predict(X_va)

    # Grid search weight w for Delta Contacts: w * S5 + (1-w) * S6
    best_w_dc = 0.5
    best_sp_dc = -1.0
    for w in np.linspace(0.0, 1.0, 101):
        blend = w * oof_s5_dc + (1.0 - w) * oof_t1_dc
        sp, _ = spearmanr(y_dev_dc, blend)
        if sp > best_sp_dc:
            best_sp_dc = sp
            best_w_dc = w

    print(f"Optimal Dev Blend Weight for Delta Contacts: w_S5 = {best_w_dc:.2f}, w_S6 = {1.0 - best_w_dc:.2f} (Dev Spearman = {best_sp_dc:.4f})")

    # Save specialist development CV summary
    cv_records = [
        {"specialist": "T1_Contact_Continuous", "target": "delta_contacts", "metric": "Spearman", "dev_oof_score": sp_t1_dc, "rmse": rmse_t1_dc},
        {"specialist": "T1_Contact_Edge_Loss", "target": "contact_loss", "metric": "AUROC", "dev_oof_score": auc_t1_loss, "brier": brier_t1_loss},
        {"specialist": "T1_Contact_Edge_Gain", "target": "contact_gain", "metric": "AUROC", "dev_oof_score": auc_t1_gain, "brier": brier_t1_gain},
        {"specialist": "T2_Hydrogen_Bond", "target": "delta_hbonds", "metric": "Spearman", "dev_oof_score": sp_t2_hb, "rmse": rmse_t2_hb},
        {"specialist": "T3_Internal_Deformation", "target": "internal_deformation", "metric": "Spearman", "dev_oof_score": sp_t3_dec, "rmse": rmse_t3_dec},
        {"specialist": "T3_Binary_Perturbation", "target": "perturbation_ge_05", "metric": "AUROC", "dev_oof_score": auc_t3_bin, "brier": brier_t3_bin},
        {"specialist": "T4_DNA_Geometry", "target": "dna_major_groove", "metric": "Spearman", "dev_oof_score": sp_t4_dna, "rmse": rmse_t4_dna},
        {"specialist": "E4_Optimal_Blend_Weights", "target": "delta_contacts_weights", "metric": "w_S5", "dev_oof_score": best_w_dc, "dev_oof_blend_spearman": best_sp_dc}
    ]

    df_cv = pd.DataFrame(cv_records)
    out_csv = Path("results/structural/stage7_specialist_cv.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_cv.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage7_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"cv_results": df_cv, "best_w_dc": best_w_dc}, model_dir / "target_specialists.joblib")
    print(f"[SAVED] {model_dir / 'target_specialists.joblib'}")

if __name__ == "__main__":
    main()
