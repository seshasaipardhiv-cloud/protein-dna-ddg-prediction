"""
07_oof_archive.py
Generates standardized, rigorous Out-Of-Fold (OOF) cross-validation predictions for:
  - Protein mutations (5-fold PDB GroupKFold on 850 training mutations)
  - DNA mutations (5-fold PDB GroupKFold on 500 gold training mutations)
  - Joint mutations (5-fold PDB GroupKFold on 1,300 clean pool mutations)
  - Interaction complexes (5-fold PDB GroupKFold on 391 affinity complexes)

Saves parquet files to results/stage2_1/oof/:
  - protein_oof_predictions.parquet
  - dna_oof_predictions.parquet
  - joint_oof_predictions.parquet
  - interaction_oof_predictions.parquet
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.ensemble import RandomForestRegressor

def run_oof_archive():
    print("=== [STAGE 2.1 - STEP 07] Generating & Archiving Out-Of-Fold (OOF) Predictions ===")
    oof_dir = "results/stage2_1/oof"
    os.makedirs(oof_dir, exist_ok=True)
    
    # Load weights
    weights_df = pd.read_parquet("data/unified_2026/stage2/manifests/experimental_uncertainty_weights.parquet").set_index("mutation_id")
    
    # -------------------------------------------------------------
    # 1. PROTEIN OOF PREDICTIONS
    # -------------------------------------------------------------
    print("1. Generating Protein OOF Predictions (850 mutations, 5 folds)...")
    prot_mat = pd.read_parquet("data/unified_2026/stage2/protein/protein_mutation_features.parquet")
    train_prot = prot_mat[~prot_mat["is_benchmark"]].copy().reset_index(drop=True)
    
    gkf = GroupKFold(n_splits=5)
    groups_prot = train_prot["pdb_id"].values
    
    # Feature blocks to archive
    num_cols_set = set(train_prot.select_dtypes(include=[np.number]).columns)
    blocks_prot = {
        "Biophysical_Deltas": [c for c in train_prot.columns if c.startswith("bio_") and c in num_cols_set],
        "ESM_Embeddings": [c for c in train_prot.columns if c.startswith("esm_") and c in num_cols_set],
        "Local_Structure_Graph": [c for c in train_prot.columns if c.startswith("topo_") and c in num_cols_set],
        "Multimodal_All": [c for c in train_prot.columns if any(c.startswith(k) for k in ["esm_", "bio_", "topo_"]) and c in num_cols_set]
    }
    
    models_prot = {
        "Ridge": lambda: Ridge(alpha=10.0),
        "HuberRegressor": lambda: HuberRegressor(alpha=1.0, max_iter=500),
        "RandomForest": lambda: RandomForestRegressor(n_estimators=100, max_depth=8, random_state=2026, n_jobs=-1)
    }
    
    prot_oof_records = []
    y_prot = train_prot["normalized_ddg_median"].values
    
    for b_name, b_cols in blocks_prot.items():
        if len(b_cols) == 0:
            continue
        X_raw = train_prot[b_cols].fillna(0.0).values
        
        for m_name, m_ctor in models_prot.items():
            preds = np.zeros(len(train_prot), dtype=np.float64)
            
            for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_raw, y_prot, groups=groups_prot)):
                sc = StandardScaler()
                X_tr = sc.fit_transform(X_raw[tr_idx])
                X_val = sc.transform(X_raw[val_idx])
                
                model = m_ctor()
                model.fit(X_tr, y_prot[tr_idx])
                p_val = model.predict(X_val)
                preds[val_idx] = p_val
                
                for idx, val_i in enumerate(val_idx):
                    mid = str(train_prot.loc[val_i, "mutation_id"])
                    pdb = str(train_prot.loc[val_i, "pdb_id"])
                    yt = float(y_prot[val_i])
                    yp = float(p_val[idx])
                    res = yp - yt
                    uw = float(weights_df.loc[mid, "sample_weight"]) if mid in weights_df.index else 1.0
                    
                    prot_oof_records.append({
                        "mutation_id": mid,
                        "pdb_id": pdb,
                        "fold": fold,
                        "y_true": round(yt, 4),
                        "y_pred": round(yp, 4),
                        "residual": round(res, 4),
                        "uncertainty_weight": round(uw, 4),
                        "model_family": m_name,
                        "feature_block": b_name
                    })
                    
    df_prot_oof = pd.DataFrame(prot_oof_records)
    out_prot_oof = f"{oof_dir}/protein_oof_predictions.parquet"
    df_prot_oof.to_parquet(out_prot_oof, index=False)
    print(f"  -> Saved {len(df_prot_oof)} protein OOF predictions to {out_prot_oof}")
    
    # -------------------------------------------------------------
    # 2. DNA OOF PREDICTIONS
    # -------------------------------------------------------------
    print("2. Generating DNA OOF Predictions (500 gold mutations, 5 folds)...")
    dna_mat = pd.read_parquet("data/unified_2026/stage2/dna/dna_mutation_features.parquet")
    gold_dna = dna_mat[dna_mat["dataset_tier"].isin(["Tier A", "Tier_A", "Gold"])].copy().reset_index(drop=True)
    if len(gold_dna) == 0:
        gold_dna = dna_mat.copy().reset_index(drop=True)
        
    dna_num_cols = set(gold_dna.select_dtypes(include=[np.number]).columns)
    dna_feats = [c for c in gold_dna.columns if any(c.startswith(k) for k in ["dna_feat_", "delta_mm_", "cg_", "roll_", "tilt_"]) and c in dna_num_cols]
    if len(dna_feats) == 0:
        dna_feats = [c for c in dna_num_cols if not any(k in c.lower() for k in ["ddg", "target", "fold", "split"])]
        
    y_dna = gold_dna["normalized_ddg_median"].values
    pdb_col_dna = "pdb_id_x" if "pdb_id_x" in gold_dna.columns else "pdb_id"
    groups_dna = gold_dna[pdb_col_dna].values
    X_dna = gold_dna[dna_feats].fillna(0.0).values
    
    dna_oof_records = []
    for m_name, m_ctor in [("Ridge", lambda: Ridge(alpha=10.0)), ("RandomForest", lambda: RandomForestRegressor(n_estimators=100, max_depth=6, random_state=2026, n_jobs=-1))]:
        for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_dna, y_dna, groups=groups_dna)):
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_dna[tr_idx])
            X_val = sc.transform(X_dna[val_idx])
            
            m = m_ctor()
            m.fit(X_tr, y_dna[tr_idx])
            p_val = m.predict(X_val)
            
            for idx, val_i in enumerate(val_idx):
                mid = str(gold_dna.loc[val_i, "mutation_id"] if "mutation_id" in gold_dna.columns else f"DNA_MUT_{val_i}")
                pdb = str(gold_dna.loc[val_i, pdb_col_dna])
                yt = float(y_dna[val_i])
                yp = float(p_val[idx])
                res = yp - yt
                uw = float(weights_df.loc[mid, "sample_weight"]) if mid in weights_df.index else 1.0
                
                dna_oof_records.append({
                    "mutation_id": mid,
                    "pdb_id": pdb,
                    "fold": fold,
                    "y_true": round(yt, 4),
                    "y_pred": round(yp, 4),
                    "residual": round(res, 4),
                    "uncertainty_weight": round(uw, 4),
                    "model_family": m_name,
                    "feature_block": "DNA_Biophysical_Shape"
                })
                
    df_dna_oof = pd.DataFrame(dna_oof_records)
    out_dna_oof = f"{oof_dir}/dna_oof_predictions.parquet"
    df_dna_oof.to_parquet(out_dna_oof, index=False)
    print(f"  -> Saved {len(df_dna_oof)} DNA OOF predictions to {out_dna_oof}")
    
    # -------------------------------------------------------------
    # 3. JOINT DELTA OOF PREDICTIONS
    # -------------------------------------------------------------
    print("3. Generating Joint Delta OOF Predictions (1,300 clean pool, 5 folds)...")
    joint_mat = pd.read_parquet("data/unified_2026/stage2/joint_delta/joint_delta_features.parquet")
    train_joint = joint_mat[~joint_mat["is_benchmark"]].copy().reset_index(drop=True)
    
    joint_num_cols = set(train_joint.select_dtypes(include=[np.number]).columns)
    joint_feats = [c for c in train_joint.columns if any(c.startswith(k) for k in ["delta_", "bio_", "esm_", "Total_", "dna_"]) and c in joint_num_cols]
    if len(joint_feats) == 0:
        joint_feats = [c for c in joint_num_cols if not any(k in c.lower() for k in ["ddg", "target", "fold", "split"])]
        
    y_joint = train_joint["normalized_ddg_median"].values
    groups_joint = train_joint["pdb_id"].values
    X_joint = train_joint[joint_feats].fillna(0.0).values
    
    joint_oof_records = []
    for m_name, m_ctor in [("Ridge", lambda: Ridge(alpha=10.0)), ("HuberRegressor", lambda: HuberRegressor(alpha=1.0, max_iter=500))]:
        for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_joint, y_joint, groups=groups_joint)):
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_joint[tr_idx])
            X_val = sc.transform(X_joint[val_idx])
            
            m = m_ctor()
            m.fit(X_tr, y_joint[tr_idx])
            p_val = m.predict(X_val)
            
            for idx, val_i in enumerate(val_idx):
                mid = str(train_joint.loc[val_i, "mutation_id"] if "mutation_id" in train_joint.columns else f"JOINT_MUT_{val_i}")
                pdb = str(train_joint.loc[val_i, "pdb_id"])
                yt = float(y_joint[val_i])
                yp = float(p_val[idx])
                res = yp - yt
                uw = float(weights_df.loc[mid, "sample_weight"]) if mid in weights_df.index else 1.0
                
                joint_oof_records.append({
                    "mutation_id": mid,
                    "pdb_id": pdb,
                    "fold": fold,
                    "y_true": round(yt, 4),
                    "y_pred": round(yp, 4),
                    "residual": round(res, 4),
                    "uncertainty_weight": round(uw, 4),
                    "model_family": m_name,
                    "feature_block": "Joint_Perturbation_Delta"
                })
                
    df_joint_oof = pd.DataFrame(joint_oof_records)
    out_joint_oof = f"{oof_dir}/joint_oof_predictions.parquet"
    df_joint_oof.to_parquet(out_joint_oof, index=False)
    print(f"  -> Saved {len(df_joint_oof)} joint OOF predictions to {out_joint_oof}")
    
    # -------------------------------------------------------------
    # 4. INTERACTION OOF PREDICTIONS
    # -------------------------------------------------------------
    print("4. Generating Interaction OOF Predictions (391 complexes, 5 folds)...")
    inter_mat = pd.read_parquet("data/unified_2026/stage2/interaction/interaction_features.parquet")
    # Use has_affinity_label column (actual schema)
    labeled_inter = inter_mat[inter_mat["has_affinity_label"] == True].copy().reset_index(drop=True)
    if len(labeled_inter) == 0:
        labeled_inter = inter_mat[inter_mat["experimental_dg_kcal_mol"].notna()].copy().reset_index(drop=True)
    
    inter_num_cols = set(labeled_inter.select_dtypes(include=[np.number]).columns)
    # Use actual column prefixes from the schema
    inter_feats = [c for c in labeled_inter.columns if any(c.startswith(k) for k in [
        "contact_count", "interface_", "hbond_count", "salt_bridge_count",
        "stacking_", "buried_sasa", "electrostatic_", "vdw_", "interface_density",
        "protein_interface", "dna_interface", "cross_interface"
    ]) and c in inter_num_cols]
    if len(inter_feats) == 0:
        inter_feats = [c for c in inter_num_cols if not any(k in c.lower() for k in ["dg", "affinity", "kd"])]
        
    # Target is experimental_dg_kcal_mol (actual schema)
    y_inter = labeled_inter["experimental_dg_kcal_mol"].values
    groups_inter = labeled_inter["pdb_id"].values
    X_inter = labeled_inter[inter_feats].fillna(0.0).values
    
    inter_oof_records = []
    for m_name, m_ctor in [("Ridge", lambda: Ridge(alpha=10.0)), ("RandomForest", lambda: RandomForestRegressor(n_estimators=100, max_depth=6, random_state=2026, n_jobs=-1))]:
        for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_inter, y_inter, groups=groups_inter)):
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_inter[tr_idx])
            X_val = sc.transform(X_inter[val_idx])
            
            m = m_ctor()
            m.fit(X_tr, y_inter[tr_idx])
            p_val = m.predict(X_val)
            
            for idx, val_i in enumerate(val_idx):
                cid = str(labeled_inter.loc[val_i, "complex_id"] if "complex_id" in labeled_inter.columns else f"COMPLEX_{val_i}")
                pdb = str(labeled_inter.loc[val_i, "pdb_id"])
                yt = float(y_inter[val_i])
                yp = float(p_val[idx])
                res = yp - yt
                
                inter_oof_records.append({
                    "mutation_id": cid,
                    "pdb_id": pdb,
                    "fold": fold,
                    "y_true": round(yt, 4),
                    "y_pred": round(yp, 4),
                    "residual": round(res, 4),
                    "uncertainty_weight": 1.0,
                    "model_family": m_name,
                    "feature_block": "Interaction_Interface_Topology"
                })
                
    df_inter_oof = pd.DataFrame(inter_oof_records)
    out_inter_oof = f"{oof_dir}/interaction_oof_predictions.parquet"
    df_inter_oof.to_parquet(out_inter_oof, index=False)
    print(f"  -> Saved {len(df_inter_oof)} interaction OOF predictions to {out_inter_oof}\n")
    
    print("All 4 OOF prediction archives successfully generated!")

if __name__ == "__main__":
    run_oof_archive()
