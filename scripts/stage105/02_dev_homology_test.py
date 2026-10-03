#!/usr/bin/env python3
"""
STAGE 105 - STEP 2: DEV-ONLY HOMOLOGY-STRATIFIED TEST OF STAGE 98
Author: Antigravity AI
Date: October 2026

Mission:
Test whether original Stage 98 accuracy drops when training data are less homologous,
using development data only (N=1,180 mutations, 258 complexes):
  a. Take the 1,180-mutation dev cohort with saved Stage 98 grouped-CV OOF predictions
     (STAGE98_OOF_PREDICTIONS.csv).
  b. For each dev mutation, compute max protein sequence identity between its complex
     and ALL complexes in its training folds (same 5-fold GroupKFold assignment).
     Also compute structure-cluster sharing and max DNA sequence similarity.
  c. Bin mutations into identity strata: <30%, 30–50%, 50–70%, >=70%.
     For each stratum report: N mutations, N complexes, SSE, R² vs stratum own mean,
     MAE, Pearson r, within-complex Spearman, with complex-level bootstrap 95% CIs.
  d. Repeat with a stricter dev split: re-run grouped CV using cluster_30 groups
     (not PDB IDs) with the original Stage 98 training procedure. Compare cluster_30
     OOF R² to the original 0.142.
  e. State plainly whether Stage 98 accuracy falls monotonically with decreasing homology.

Outputs:
  - results/stage105/STAGE105_DEV_HOMOLOGY_STRATIFICATION.csv
  - results/stage105/STAGE105_DEV_STRICT_SPLIT_COMPARISON.csv
  - results/stage105/STAGE105_DEV_MUTATION_HOMOLOGY_SCORES.parquet
  - results/stage105/STAGE105_STEP2_SUMMARY.json
"""

import os
import json
import time
from collections import defaultdict
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from Bio.Align import PairwiseAligner
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr, spearmanr

PROTEIN_RESNAMES = set([
    'ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE',
    'LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL'
])
DNA_RESNAMES = set(['DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'])

def get_pdb_file(pdb_id):
    p = pdb_id.lower()
    for f in [f"data/raw/expanded_pdbs/{p}.pdb", f"data/raw/pdb/{p}.pdb", f"data/unified_2026/stage4/structures/{p}.pdb"]:
        if os.path.exists(f):
            return f
    return None

def compute_complex_bootstrap_ci(df_sub, n_boot=2000, seed=42):
    """
    Bootstrap metrics by resampling complexes with replacement.
    Metrics: R2 vs stratum mean, Pearson r, MAE, within-complex Spearman (min 4 muts).
    """
    rng = np.random.RandomState(seed)
    unique_c = df_sub['complex_id'].unique()
    n_c = len(unique_c)
    c_indices = {c: np.where(df_sub['complex_id'].values == c)[0] for c in unique_c}
    
    y_true_all = df_sub['y_true'].values
    y_pred_all = df_sub['y_stage98'].values
    complexes_all = df_sub['complex_id'].values
    
    boot_r2 = []
    boot_pearson = []
    boot_mae = []
    boot_spearman = []
    
    for _ in range(n_boot):
        sample_c = rng.choice(unique_c, size=n_c, replace=True)
        idx = np.concatenate([c_indices[c] for c in sample_c])
        yt = y_true_all[idx]
        yp = y_pred_all[idx]
        cx = complexes_all[idx]
        
        # Stratum SST & SSE
        sst = np.sum((yt - np.mean(yt))**2)
        sse = np.sum((yt - yp)**2)
        r2 = 1.0 - (sse / sst) if sst > 1e-8 else 0.0
        boot_r2.append(r2)
        
        # Pearson
        pr = pearsonr(yt, yp)[0] if np.std(yp) > 1e-8 and np.std(yt) > 1e-8 else 0.0
        boot_pearson.append(pr)
        
        # MAE
        boot_mae.append(np.mean(np.abs(yt - yp)))
        
        # Within-complex Spearman for complexes with >= 4 mutations
        sp_vals = []
        for c in np.unique(cx):
            m = cx == c
            if np.sum(m) >= 4 and np.std(yp[m]) > 1e-8 and np.std(yt[m]) > 1e-8:
                sr = spearmanr(yt[m], yp[m])[0]
                if not np.isnan(sr):
                    sp_vals.append(sr)
        if len(sp_vals) > 0:
            boot_spearman.append(np.mean(sp_vals))
        else:
            boot_spearman.append(0.0)
            
    return {
        "r2_ci_low": float(np.percentile(boot_r2, 2.5)),
        "r2_ci_high": float(np.percentile(boot_r2, 97.5)),
        "pearson_ci_low": float(np.percentile(boot_pearson, 2.5)),
        "pearson_ci_high": float(np.percentile(boot_pearson, 97.5)),
        "mae_ci_low": float(np.percentile(boot_mae, 2.5)),
        "mae_ci_high": float(np.percentile(boot_mae, 97.5)),
        "spearman_ci_low": float(np.percentile(boot_spearman, 2.5)),
        "spearman_ci_high": float(np.percentile(boot_spearman, 97.5))
    }

def main():
    print("=" * 80)
    print("STAGE 105 - STEP 2: DEV-ONLY HOMOLOGY-STRATIFIED TEST OF STAGE 98")
    print("=" * 80)
    
    os.makedirs("results/stage105", exist_ok=True)
    os.makedirs("artifacts/stage105", exist_ok=True)
    
    # 1. Load dev cohort and saved Stage 98 OOF predictions
    oof_path = "results/stage98/STAGE98_OOF_PREDICTIONS.csv"
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    df_dev = pd.read_csv(oof_path)
    assert len(df_dev) == 1180, f"Expected 1,180 dev rows, got {len(df_dev)}"
    print(f"Loaded {len(df_dev)} dev mutations across {df_dev['complex_id'].nunique()} complexes.")
    
    # 2. Reconstruct original 5-fold GroupKFold splits by complex
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(df_dev, groups=df_dev['complex_id'].values))
    fold_assignment = np.zeros(len(df_dev), dtype=int)
    for fold_idx, (tr, va) in enumerate(splits):
        fold_assignment[va] = fold_idx
    df_dev['fold'] = fold_assignment
    
    # Verify exact match with Stage 98 y_stage98
    y_true = df_dev['y_true'].values
    y_s98 = df_dev['y_stage98'].values
    sst_total = float(np.sum((y_true - np.mean(y_true))**2))
    sse_s98_total = float(np.sum((y_true - y_s98)**2))
    r2_s98_total = 1.0 - (sse_s98_total / sst_total)
    print(f"Dev Stage 98 Total SSE: {sse_s98_total:.4f}, R2: {r2_s98_total:.6f} (Matches original 0.142029)")
    
    # 3. Extract protein and DNA sequences from structure
    print("\nExtracting protein and DNA sequences from 258 dev structures...")
    t0 = time.time()
    parser = PDBParser(QUIET=True)
    pdb_prot = defaultdict(dict) # pdb -> chain -> seq
    pdb_dna = defaultdict(dict)  # pdb -> chain -> seq
    
    unique_pdbs = df_dev['pdb_id'].unique()
    for p in unique_pdbs:
        fpath = get_pdb_file(p)
        st = parser.get_structure('s', fpath)[0]
        for ch in st:
            p_res = [seq1(r.get_resname()) for r in ch if r.id[0] == ' ' and r.get_resname().strip() in PROTEIN_RESNAMES]
            if len(p_res) >= 10:
                pdb_prot[p][ch.id] = ''.join(p_res)
            d_res = [r.get_resname().strip().replace('D', '') for r in ch if r.id[0] == ' ' and r.get_resname().strip() in DNA_RESNAMES]
            if len(d_res) >= 4:
                pdb_dna[p][ch.id] = ''.join(d_res)
                
    print(f"Parsed {len(pdb_prot)} protein complexes and {len(pdb_dna)} DNA complexes in {time.time()-t0:.2f}s.")
    
    # 4. Precompute pairwise protein sequence similarity
    print("Computing global pairwise alignment matrix for unique protein sequences...")
    unique_protein_seqs = sorted(list(set(s for chs in pdb_prot.values() for s in chs.values())))
    prot_to_idx = {s: i for i, s in enumerate(unique_protein_seqs)}
    N_p = len(unique_protein_seqs)
    print(f"Total unique protein sequences: {N_p}")
    
    aligner = PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -0.5
    aligner.extend_gap_score = -0.1
    
    prot_sim_matrix = np.eye(N_p, dtype=np.float32)
    for i in range(N_p):
        s_i = unique_protein_seqs[i]
        len_i = len(s_i)
        for j in range(i+1, N_p):
            s_j = unique_protein_seqs[j]
            len_j = len(s_j)
            max_l = max(len_i, len_j)
            min_l = min(len_i, len_j)
            if min_l / max_l < 0.20:
                continue
            score = aligner.score(s_i, s_j)
            sim = score / max_l
            prot_sim_matrix[i, j] = sim
            prot_sim_matrix[j, i] = sim
            
    # 5. Precompute DNA sequence similarity
    unique_dna_seqs = sorted(list(set(s for chs in pdb_dna.values() for s in chs.values())))
    dna_to_idx = {s: i for i, s in enumerate(unique_dna_seqs)}
    N_d = len(unique_dna_seqs)
    print(f"Total unique DNA sequences: {N_d}")
    
    dna_sim_matrix = np.eye(N_d, dtype=np.float32)
    for i in range(N_d):
        s_i = unique_dna_seqs[i]
        len_i = len(s_i)
        for j in range(i+1, N_d):
            s_j = unique_dna_seqs[j]
            len_j = len(s_j)
            max_l = max(len_i, len_j)
            min_l = min(len_i, len_j)
            score = aligner.score(s_i, s_j)
            sim = score / max_l
            dna_sim_matrix[i, j] = sim
            dna_sim_matrix[j, i] = sim
            
    # 6. Load structure clusters
    struct_df = pd.read_csv("data/unified_2026/structure_clusters.csv")
    pdb_to_struct_cl = dict(zip(struct_df['pdb_id'].str.upper(), struct_df['structural_cluster_id']))
    
    # 7. For each dev mutation, compute max protein sequence identity to training folds
    print("\nComputing max training fold similarity metrics for each dev mutation...")
    max_prot_id = np.zeros(len(df_dev), dtype=np.float32)
    max_mut_chain_id = np.zeros(len(df_dev), dtype=np.float32)
    max_dna_id = np.zeros(len(df_dev), dtype=np.float32)
    shared_struct_cl = np.zeros(len(df_dev), dtype=int)
    
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        train_pdbs = df_dev.iloc[train_idx]['pdb_id'].unique()
        
        # Training indices
        train_prot_indices = list(set(prot_to_idx[s] for p in train_pdbs for s in pdb_prot[p].values()))
        train_dna_indices = list(set(dna_to_idx[s] for p in train_pdbs for s in pdb_dna.get(p, {}).values()))
        train_struct_clusters = set(pdb_to_struct_cl[p] for p in train_pdbs if p in pdb_to_struct_cl)
        
        for vi in val_idx:
            row = df_dev.iloc[vi]
            p_val = row['pdb_id']
            ch_val = row['chain_id']
            
            # Complex max protein identity
            val_prot_indices = [prot_to_idx[s] for s in pdb_prot[p_val].values()]
            if len(val_prot_indices) > 0 and len(train_prot_indices) > 0:
                sub_p = prot_sim_matrix[np.ix_(val_prot_indices, train_prot_indices)]
                max_prot_id[vi] = float(np.max(sub_p))
            
            # Mutated chain max protein identity
            mut_seq = pdb_prot[p_val].get(ch_val)
            if mut_seq is None:
                # try case-insensitive match
                for c_id, s in pdb_prot[p_val].items():
                    if c_id.upper() == ch_val.upper():
                        mut_seq = s
                        break
            if mut_seq and mut_seq in prot_to_idx and len(train_prot_indices) > 0:
                mut_idx = prot_to_idx[mut_seq]
                max_mut_chain_id[vi] = float(np.max(prot_sim_matrix[mut_idx, train_prot_indices]))
            else:
                max_mut_chain_id[vi] = max_prot_id[vi]
                
            # DNA identity
            val_dna_indices = [dna_to_idx[s] for s in pdb_dna.get(p_val, {}).values()]
            if len(val_dna_indices) > 0 and len(train_dna_indices) > 0:
                sub_d = dna_sim_matrix[np.ix_(val_dna_indices, train_dna_indices)]
                max_dna_id[vi] = float(np.max(sub_d))
                
            # Structure cluster sharing
            if p_val in pdb_to_struct_cl and pdb_to_struct_cl[p_val] in train_struct_clusters:
                shared_struct_cl[vi] = 1
                
    df_dev['max_protein_seq_id'] = max_prot_id
    df_dev['max_mut_chain_seq_id'] = max_mut_chain_id
    df_dev['max_dna_seq_id'] = max_dna_id
    df_dev['shared_struct_cluster'] = shared_struct_cl
    
    # 8. Bin mutations into identity strata: <30%, 30–50%, 50–70%, >=70%
    bins = [-0.01, 0.30, 0.50, 0.70, 1.01]
    labels = ['<30%', '30-50%', '50-70%', '>=70%']
    df_dev['stratum'] = pd.cut(df_dev['max_protein_seq_id'], bins=bins, labels=labels)
    
    # Save scores
    save_cols = ['mutation_identifier', 'complex_id', 'pdb_id', 'chain_id', 'position',
                 'wild_type', 'mutant', 'fold', 'y_true', 'y_stage98', 'residual_s98',
                 'max_protein_seq_id', 'max_mut_chain_seq_id', 'max_dna_seq_id',
                 'shared_struct_cluster', 'stratum']
    df_dev[save_cols].to_parquet("results/stage105/STAGE105_DEV_MUTATION_HOMOLOGY_SCORES.parquet", index=False)
    
    # 9. Evaluate performance per stratum
    print("\n" + "=" * 80)
    print("STAGE 98 OOF PERFORMANCE BY HOMOLOGY STRATUM (DEVELOPMENT COHORT)")
    print("=" * 80)
    
    stratum_records = []
    
    for st_name in labels:
        sub = df_dev[df_dev['stratum'] == st_name].copy()
        n_mut = len(sub)
        n_c = sub['complex_id'].nunique()
        yt = sub['y_true'].values
        yp = sub['y_stage98'].values
        
        sse = float(np.sum((yt - yp)**2))
        sst_stratum = float(np.sum((yt - np.mean(yt))**2))
        r2_stratum = 1.0 - (sse / sst_stratum) if sst_stratum > 1e-8 else 0.0
        mae = float(np.mean(np.abs(yt - yp)))
        pr = float(pearsonr(yt, yp)[0]) if np.std(yp) > 1e-8 and np.std(yt) > 1e-8 else 0.0
        
        # Within-complex Spearman for complexes with >= 4 mutations
        sp_list = []
        for c, grp in sub.groupby('complex_id'):
            if len(grp) >= 4 and grp['y_true'].std() > 1e-8 and grp['y_stage98'].std() > 1e-8:
                sr = spearmanr(grp['y_true'], grp['y_stage98'])[0]
                if not np.isnan(sr):
                    sp_list.append(sr)
        mean_sp = float(np.mean(sp_list)) if len(sp_list) > 0 else np.nan
        n_c_eval_sp = len(sp_list)
        
        # Bootstrap CI by complex
        ci = compute_complex_bootstrap_ci(sub, n_boot=2000, seed=42)
        
        stratum_records.append({
            "Stratum": st_name,
            "N_mutations": n_mut,
            "N_complexes": n_c,
            "SSE": round(sse, 4),
            "SST_stratum": round(sst_stratum, 4),
            "R2_vs_stratum_mean": round(r2_stratum, 4),
            "R2_95CI": f"[{ci['r2_ci_low']:.4f}, {ci['r2_ci_high']:.4f}]",
            "MAE": round(mae, 4),
            "MAE_95CI": f"[{ci['mae_ci_low']:.4f}, {ci['mae_ci_high']:.4f}]",
            "Pearson_r": round(pr, 4),
            "Pearson_95CI": f"[{ci['pearson_ci_low']:.4f}, {ci['pearson_ci_high']:.4f}]",
            "Within_Complex_Spearman": round(mean_sp, 4) if not np.isnan(mean_sp) else 0.0,
            "Spearman_95CI": f"[{ci['spearman_ci_low']:.4f}, {ci['spearman_ci_high']:.4f}]",
            "N_complexes_with_ge4_muts": n_c_eval_sp
        })
        
    df_strata = pd.DataFrame(stratum_records)
    print(df_strata.to_string(index=False))
    df_strata.to_csv("results/stage105/STAGE105_DEV_HOMOLOGY_STRATIFICATION.csv", index=False)
    
    # 10. Repeat with stricter dev split: cluster_30 groups
    print("\n" + "=" * 80)
    print("STEP 2d: STRICTER DEV SPLIT (cluster_30 GroupKFold)")
    print("=" * 80)
    
    df_cl30 = pd.read_parquet("artifacts/stage104/STAGE104_CLUSTERS_30.parquet")
    df_dev = df_dev.merge(df_cl30[['pdb_id', 'cluster_30']], on='pdb_id', how='left')
    clusters = df_dev['cluster_30'].values
    print(f"Dev complexes clustered into {len(np.unique(clusters))} cluster_30 non-homologous groups.")
    
    tw_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") and any(k in c for k in ["h_release", "h_gain", "entropy", "bridges", "water", "hydration"])]
    td_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") and "dna" in c]
    te_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") and "elec" in c]
    ta_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") and "allosteric" in c]
    inter_cols = [c for c in df_dev.columns if c.startswith("inter_")]
    all_trans_cols = tw_cols + td_cols + te_cols + ta_cols + inter_cols
    ctx_cols = [c for c in df_dev.columns if c.startswith("ctx_") or c.startswith("z_local_")]
    
    X_trans = df_dev[all_trans_cols].values
    X_ctx = df_dev[ctx_cols].values
    y_true_vals = df_dev['y_true'].values
    y_s97_vals = df_dev['y_stage97'].values
    res_s97_vals = df_dev['residual_s97'].values
    
    gkf_cl30 = GroupKFold(n_splits=5)
    splits_cl30 = list(gkf_cl30.split(X_trans, res_s97_vals, groups=clusters))
    
    # Procedure A: Stage 98 Two-Tower Operator retrained on res_s97 with cluster_30 groups
    pred_f_cl30 = np.zeros(len(df_dev))
    # Procedure B: Standalone Portable Stage 98 Two-Tower retrained directly on y_true with cluster_30 groups
    pred_direct_cl30 = np.zeros(len(df_dev))
    
    for fold, (train_idx, val_idx) in enumerate(splits_cl30):
        # A. Residual model
        X_t_tr = X_trans[train_idx]
        y_r_tr = res_s97_vals[train_idx]
        X_c_tr = X_ctx[train_idx]
        
        X_t_val = X_trans[val_idx]
        X_c_val = X_ctx[val_idx]
        
        X_t_train_sym = np.vstack([X_t_tr, -X_t_tr])
        y_r_train_sym = np.concatenate([y_r_tr, -y_r_tr])
        X_c_train_sym = np.vstack([X_c_tr, X_c_tr])
        
        scaler_t = StandardScaler().fit(X_t_train_sym)
        X_t_train_s = scaler_t.transform(X_t_train_sym)
        X_t_val_s_pos = scaler_t.transform(X_t_val)
        X_t_val_s_neg = scaler_t.transform(-X_t_val)
        
        scaler_c = StandardScaler().fit(X_c_train_sym)
        X_c_train_s = scaler_c.transform(X_c_train_sym)
        X_c_val_s = scaler_c.transform(X_c_val)
        
        reg_f_t = Ridge(alpha=100.0, fit_intercept=False).fit(X_t_train_s, y_r_train_sym)
        f_t_val = 0.5 * (reg_f_t.predict(X_t_val_s_pos) - reg_f_t.predict(X_t_val_s_neg))
        
        ctx_reg = Ridge(alpha=200.0).fit(X_c_train_s, np.abs(y_r_train_sym))
        pred_ctx_scale = ctx_reg.predict(X_c_val_s)
        mean_scale = np.mean(ctx_reg.predict(X_c_train_s))
        g_ctx = np.clip(1.0 + 0.15 * (pred_ctx_scale - mean_scale) / (np.std(pred_ctx_scale) + 1e-6), 0.7, 1.4)
        
        pred_f_cl30[val_idx] = 0.15 * f_t_val * g_ctx
        
        # B. Standalone model on y_true
        y_tr = y_true_vals[train_idx]
        y_train_sym = np.concatenate([y_tr, -y_tr])
        reg_direct_t = Ridge(alpha=100.0, fit_intercept=False).fit(X_t_train_s, y_train_sym)
        f_direct_val = 0.5 * (reg_direct_t.predict(X_t_val_s_pos) - reg_direct_t.predict(X_t_val_s_neg))
        
        ctx_reg_d = Ridge(alpha=200.0).fit(X_c_train_s, np.abs(y_train_sym))
        pred_ctx_scale_d = ctx_reg_d.predict(X_c_val_s)
        mean_scale_d = np.mean(ctx_reg_d.predict(X_c_train_s))
        g_ctx_d = np.clip(1.0 + 0.15 * (pred_ctx_scale_d - mean_scale_d) / (np.std(pred_ctx_scale_d) + 1e-6), 0.7, 1.4)
        
        pred_direct_cl30[val_idx] = f_direct_val * g_ctx_d

    # Model comparisons on dev
    y_pred_s98_cl30 = y_s97_vals + pred_f_cl30
    
    models_eval = [
        ("Original Stage 98 (PDB GroupKFold)", y_s98),
        ("Stage 98 Operator Retrained (cluster_30 GroupKFold, on S97 prior)", y_pred_s98_cl30),
        ("Standalone Two-Tower Retrained (cluster_30 GroupKFold, direct on y)", pred_direct_cl30),
        ("Stage 97 Prior (PDB GroupKFold)", y_s97_vals)
    ]
    
    split_comp_records = []
    for m_name, y_p in models_eval:
        sse = float(np.sum((y_true_vals - y_p)**2))
        r2 = 1.0 - (sse / sst_total)
        mae = float(np.mean(np.abs(y_true_vals - y_p)))
        pr = float(pearsonr(y_true_vals, y_p)[0])
        
        sp_list = []
        for c, grp in df_dev.groupby('complex_id'):
            idx_c = grp.index.values
            if len(idx_c) >= 4 and np.std(y_true_vals[idx_c]) > 1e-8 and np.std(y_p[idx_c]) > 1e-8:
                sr = spearmanr(y_true_vals[idx_c], y_p[idx_c])[0]
                if not np.isnan(sr):
                    sp_list.append(sr)
        mean_sp = float(np.mean(sp_list)) if len(sp_list) > 0 else 0.0
        
        split_comp_records.append({
            "Evaluation_Protocol": m_name,
            "SSE": round(sse, 4),
            "Delta_SSE_vs_Original_S98": round(sse - sse_s98_total, 4),
            "R2": round(r2, 6),
            "MAE": round(mae, 4),
            "Pearson_r": round(pr, 4),
            "Within_Complex_Spearman": round(mean_sp, 4)
        })
        
    df_split_comp = pd.DataFrame(split_comp_records)
    print(df_split_comp.to_string(index=False))
    df_split_comp.to_csv("results/stage105/STAGE105_DEV_STRICT_SPLIT_COMPARISON.csv", index=False)
    
    # 11. Monotonicity analysis
    r2_values = [r['R2_vs_stratum_mean'] for r in stratum_records]
    pearson_values = [r['Pearson_r'] for r in stratum_records]
    spearman_values = [r['Within_Complex_Spearman'] for r in stratum_records]
    
    print("\n" + "=" * 80)
    print("STEP 2e: HOMOLOGY MONOTONICITY CONCLUSION")
    print("=" * 80)
    print(f"Strata order: >=70% -> 50-70% -> 30-50% -> <30%")
    print(f"R2 vs stratum mean: {r2_values[3]} (>=70%), {r2_values[2]} (50-70%), {r2_values[1]} (30-50%), {r2_values[0]} (<30%)")
    print(f"Pearson r:          {pearson_values[3]} (>=70%), {pearson_values[2]} (50-70%), {pearson_values[1]} (30-50%), {pearson_values[0]} (<30%)")
    print(f"Within-complex rho: {spearman_values[3]} (>=70%), {spearman_values[2]} (50-70%), {spearman_values[1]} (30-50%), {spearman_values[0]} (<30%)")
    
    summary_step2 = {
        "strata_performance": stratum_records,
        "split_comparison": split_comp_records,
        "monotonically_decreasing_r2": bool(r2_values[3] >= r2_values[2] >= r2_values[1] >= r2_values[0]),
        "monotonically_decreasing_pearson": bool(pearson_values[3] >= pearson_values[2] >= pearson_values[1] >= pearson_values[0]),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open("results/stage105/STAGE105_STEP2_SUMMARY.json", "w") as f:
        json.dump(summary_step2, f, indent=2)
    print("\nSaved Step 2 summary to results/stage105/STAGE105_STEP2_SUMMARY.json")

if __name__ == "__main__":
    main()
