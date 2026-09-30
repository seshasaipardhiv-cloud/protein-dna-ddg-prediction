"""
04_domain_shift_and_compression.py
Executes domain shift diagnostics, feature redundancy, representation compression,
and cross-modal transfer diagnostics:
  - Adversarial domain classifiers across all representation blocks
  - Pairwise correlation and redundancy across blocks
  - Representation compression: Raw vs PCA-compressed vs Bottleneck
  - Cross-modal exploratory transfer (Protein -> DNA, DNA -> Protein)
  - Generates:
      results/stage2_1/domain_shift_report.csv
      results/stage2_1/feature_redundancy_matrix.csv
      results/stage2_1/representation_compression.csv
      results/stage2_1/cross_modal_transfer.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.preprocessing import StandardScaler

def run_domain_and_compression():
    print("=== [STAGE 2.1 - STEP 04] Domain Shift, Redundancy, Compression & Cross-Modal Transfer ===")
    res_dir = "results/stage2_1"
    os.makedirs(res_dir, exist_ok=True)
    
    prot_mat = pd.read_parquet("data/unified_2026/stage2/protein/protein_mutation_features.parquet")
    dna_mat = pd.read_parquet("data/unified_2026/stage2/dna/dna_mutation_features.parquet")
    num_cols_set = set(prot_mat.select_dtypes(include=[np.number]).columns)
    
    esm_cols = [c for c in prot_mat.columns if c.startswith("esm_") and c in num_cols_set]
    graph_cols = [c for c in prot_mat.columns if any(k in c for k in ["node_count", "edge_count", "avg_degree", "clustering_coefficient", "delta_volume", "delta_graph_degree", "contacts_"]) and c in num_cols_set]
    energy_cols = [c for c in prot_mat.columns if any(k in c for k in ["Delta_E", "E_elec", "E_vdw", "E_solv", "E_hbond", "Total_MM"]) and c in num_cols_set]
    bio_cols = [c for c in prot_mat.columns if c.startswith("bio_") and c in num_cols_set]
    topo_cols = [c for c in prot_mat.columns if c.startswith("topo_") and c in num_cols_set]
    
    # -------------------------------------------------------------
    # 1. DOMAIN SHIFT AUDIT
    # -------------------------------------------------------------
    print("1. Running Adversarial Domain Discriminators...")
    y_domain = prot_mat["is_benchmark"].astype(int).values
    cv_domain = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    
    domain_blocks = [
        ("ESM2_Sequence_Embeddings", esm_cols),
        ("Multiscale_Graph_Features", graph_cols),
        ("Molecular_Mechanics_Energy", energy_cols),
        ("Biophysical_Property_Deltas", bio_cols),
        ("Network_Topology_Interface", topo_cols),
        ("Full_Multimodal_Composite", esm_cols + graph_cols + energy_cols + bio_cols + topo_cols)
    ]
    
    domain_results = []
    for b_name, cols in domain_blocks:
        X = prot_mat[cols].fillna(0.0).values
        oof_probs = np.zeros(len(y_domain))
        
        for trn_idx, val_idx in cv_domain.split(X, y_domain):
            sc = StandardScaler()
            X_tr = sc.fit_transform(X[trn_idx])
            X_va = sc.transform(X[val_idx])
            clf = LogisticRegression(max_iter=1000, C=0.1, random_state=2026)
            clf.fit(X_tr, y_domain[trn_idx])
            oof_probs[val_idx] = clf.predict_proba(X_va)[:, 1]
            
        roc = float(roc_auc_score(y_domain, oof_probs))
        pr = float(average_precision_score(y_domain, oof_probs))
        acc = float(accuracy_score(y_domain, (oof_probs >= 0.5).astype(int)))
        
        severity = "MINIMAL_SHIFT" if roc < 0.65 else "MODERATE_SHIFT" if roc < 0.85 else "SUBSTANTIAL_SHIFT"
        
        domain_results.append({
            "representation_block": b_name,
            "feature_count": len(cols),
            "domain_roc_auc": round(roc, 4),
            "domain_pr_auc": round(pr, 4),
            "domain_accuracy": round(acc, 4),
            "shift_severity": severity
        })
        
    df_domain = pd.DataFrame(domain_results)
    out_domain = f"{res_dir}/domain_shift_report.csv"
    df_domain.to_csv(out_domain, index=False)
    print(f"Saved domain shift report to {out_domain}")
    
    # -------------------------------------------------------------
    # 2. FEATURE REDUNDANCY & CROSS-BLOCK CORRELATION
    # -------------------------------------------------------------
    print("2. Computing Cross-Block Feature Redundancy...")
    # Representative summary vectors per block (mean feature per sample)
    block_summaries = {}
    for b_name, cols in domain_blocks[:-1]:
        sc = StandardScaler()
        block_summaries[b_name] = sc.fit_transform(prot_mat[cols].fillna(0.0).values).mean(axis=1)
        
    df_blocks = pd.DataFrame(block_summaries)
    corr_matrix = df_blocks.corr(method="pearson")
    out_corr = f"{res_dir}/feature_redundancy_matrix.csv"
    corr_matrix.to_csv(out_corr)
    print(f"Saved cross-block redundancy matrix to {out_corr}")
    
    # -------------------------------------------------------------
    # 3. REPRESENTATION COMPRESSION TEST
    # -------------------------------------------------------------
    print("3. Evaluating Representation Compression (Raw vs PCA vs Bottleneck)...")
    train_prot = prot_mat[~prot_mat["is_benchmark"]].copy()
    y_tr = train_prot["normalized_ddg_median"].values
    groups = train_prot["pdb_id"].values
    
    esm_raw = train_prot[esm_cols].fillna(0.0).values
    
    compression_rows = []
    gkf = GroupKFold(n_splits=5)
    
    for comp_type, n_comp in [("Raw_Embedding", esm_raw.shape[1]), ("PCA_64_Components", 64), ("PCA_32_Components", 32), ("PCA_16_Components", 16)]:
        oof_preds = np.zeros(len(train_prot))
        
        for trn_idx, val_idx in gkf.split(esm_raw, y_tr, groups=groups):
            sc = StandardScaler()
            X_tr_sc = sc.fit_transform(esm_raw[trn_idx])
            X_va_sc = sc.transform(esm_raw[val_idx])
            
            if "PCA" in comp_type:
                pca = PCA(n_components=n_comp, random_state=2026)
                X_tr_f = pca.fit_transform(X_tr_sc)
                X_va_f = pca.transform(X_va_sc)
            else:
                X_tr_f = X_tr_sc
                X_va_f = X_va_sc
                
            rf = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=2026, n_jobs=-1)
            rf.fit(X_tr_f, y_tr[trn_idx])
            oof_preds[val_idx] = rf.predict(X_va_f)
            
        r_val, _ = pearsonr(y_tr, oof_preds)
        r2_val = r2_score(y_tr, oof_preds)
        mae_val = mean_absolute_error(y_tr, oof_preds)
        
        compression_rows.append({
            "compression_scheme": comp_type,
            "latent_dimensions": n_comp,
            "cv_grouped_pearson_r": round(float(r_val), 4),
            "cv_grouped_r2": round(float(r2_val), 4),
            "cv_grouped_mae": round(float(mae_val), 4),
            "compression_efficiency": f"{esm_raw.shape[1] / max(1, n_comp):.1f}x"
        })
        
    df_comp = pd.DataFrame(compression_rows)
    out_comp = f"{res_dir}/representation_compression.csv"
    df_comp.to_csv(out_comp, index=False)
    print(f"Saved representation compression evaluation to {out_comp}")
    
    # -------------------------------------------------------------
    # 4. CROSS-MODAL EXPLORATORY TRANSFER
    # -------------------------------------------------------------
    print("4. Evaluating Cross-Modal Transfer (Protein -> DNA & DNA -> Protein)...")
    # Shared biophysical/perturbation features common to both branches
    shared_features = [
        "delta_volume_A3", "abs_delta_volume_A3", "delta_charge", "abs_delta_charge",
        "contacts_lost", "contacts_gained", "net_contact_change", "hbond_lost", "hbond_gained",
        "Delta_E_vdw_kcal", "Delta_E_elec_kcal", "Delta_E_solv_kcal", "Delta_E_hbond_kcal", "Total_MM_Energy_Delta_kcal"
    ]
    
    # Filter features present in both
    shared_cols = [c for c in shared_features if c in prot_mat.columns and c in dna_mat.columns]
    
    train_dna = dna_mat[dna_mat.get("in_clean_train_pool", pd.Series([True]*len(dna_mat)))].copy()
    
    X_prot_shared = train_prot[shared_cols].fillna(0.0).values
    y_prot = train_prot["normalized_ddg_median"].values
    
    X_dna_shared = train_dna[shared_cols].fillna(0.0).values
    y_dna = train_dna["normalized_ddg_median"].values
    
    transfer_rows = []
    
    # Direction 1: Train on Protein -> Predict on DNA
    sc_p = StandardScaler()
    X_p_sc = sc_p.fit_transform(X_prot_shared)
    X_d_sc = sc_p.transform(X_dna_shared)
    
    model_p = Ridge(alpha=10.0)
    model_p.fit(X_p_sc, y_prot)
    pred_dna = model_p.predict(X_d_sc)
    r_p2d, _ = pearsonr(y_dna, pred_dna)
    r2_p2d = r2_score(y_dna, pred_dna)
    mae_p2d = mean_absolute_error(y_dna, pred_dna)
    
    transfer_rows.append({
        "direction": "Protein_to_DNA",
        "train_cohort": f"Protein Clean Pool (n={len(train_prot)})",
        "test_cohort": f"DNA Clean Pool (n={len(train_dna)})",
        "shared_features_count": len(shared_cols),
        "transfer_pearson_r": round(float(r_p2d), 4),
        "transfer_r2": round(float(r2_p2d), 4),
        "transfer_mae": round(float(mae_p2d), 4),
        "feasibility": "FEASIBLE" if r_p2d > 0.15 else "MARGINAL"
    })
    
    # Direction 2: Train on DNA -> Predict on Protein
    sc_d = StandardScaler()
    X_d_sc2 = sc_d.fit_transform(X_dna_shared)
    X_p_sc2 = sc_d.transform(X_prot_shared)
    
    model_d = Ridge(alpha=10.0)
    model_d.fit(X_d_sc2, y_dna)
    pred_prot = model_d.predict(X_p_sc2)
    r_d2p, _ = pearsonr(y_prot, pred_prot)
    r2_d2p = r2_score(y_prot, pred_prot)
    mae_d2p = mean_absolute_error(y_prot, pred_prot)
    
    transfer_rows.append({
        "direction": "DNA_to_Protein",
        "train_cohort": f"DNA Clean Pool (n={len(train_dna)})",
        "test_cohort": f"Protein Clean Pool (n={len(train_prot)})",
        "shared_features_count": len(shared_cols),
        "transfer_pearson_r": round(float(r_d2p), 4),
        "transfer_r2": round(float(r2_d2p), 4),
        "transfer_mae": round(float(mae_d2p), 4),
        "feasibility": "FEASIBLE" if r_d2p > 0.15 else "MARGINAL"
    })
    
    df_trans = pd.DataFrame(transfer_rows)
    out_trans = f"{res_dir}/cross_modal_transfer.csv"
    df_trans.to_csv(out_trans, index=False)
    print(f"Saved cross-modal transfer diagnostics to {out_trans}\n")
    return df_domain, df_comp, df_trans

if __name__ == "__main__":
    run_domain_and_compression()
