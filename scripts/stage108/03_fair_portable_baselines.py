#!/usr/bin/env python3
"""
STAGE 108 - SCRIPT 03: FAIR PORTABLE BASELINES ON DEV + T
Author: Antigravity AI
Date: October 2026

Mission (Step 3):
1. Combine pooled dev (1,180) plus T (661) complexes = 1,841 mutations.
   - NO use of y_stage66..y_stage98 as input or target.
   - Targets: y_true only.
   - Features: identical 71 portable features for all models.
2. Grouping:
   - Direct-identity-based groups (single-linkage on the validated BLOSUM62/MMseqs2 metric at 30%).
   - Guarantee zero cross-fold homology (all val complexes < 30% identity to train folds).
3. Models (same features, same folds):
   - Global mean
   - Ridge (alpha chosen by inner grouped CV)
   - HistGradientBoosting (shallow, min leaf >= 20, inner grouped CV for 3 settings)
   - LightGBM (shallow, min leaf >= 20, inner grouped CV for 3 settings)
   - Portable Stage 98 Two-Tower (odd transition symmetry + context gating)
4. Evaluation:
   - 5 repeats of 5-fold grouped CV.
   - Report relative error (SSE/SST with cohort's own mean), MAE/MAD, within-complex Spearman (complexes >= 4 muts).
   - Complex-level bootstrap 95% CI (1,000 resamples) for all metrics.
   - Paired complex-level bootstrap vs Global Mean baseline (Delta RelErr and Delta rho with 95% CI).
   - Stratified evaluation across <30%, 30-50%, and >=50% identity to training folds.

Outputs:
  - results/stage108/STAGE108_PORTABLE_BASELINES_SUMMARY.json
  - results/stage108/STAGE108_PORTABLE_BASELINES_TABLE.csv
  - results/stage108/STAGE108_PORTABLE_BASELINES_STRATIFIED.csv
"""

import os
import sys
import json
import time
import subprocess
import tempfile
from collections import defaultdict
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.Align import PairwiseAligner
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

# --- HELPER FUNCTIONS ---

def find_pdb(pdb_id):
    p = pdb_id.lower()
    for f in [f"data/raw/expanded_pdbs/{p}.pdb", f"data/raw/pdb/{p}.pdb", f"data/unified_2026/stage4/structures/{p}.pdb"]:
        if os.path.exists(f):
            return f
    return None

AA3_TO_1 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'
}

def extract_protein_chains(pdb_id, pdb_path):
    parser = PDBParser(QUIET=True)
    chains = {}
    try:
        structure = parser.get_structure(pdb_id, pdb_path)
        model = structure[0]
        for chain in model:
            ch_id = chain.id
            seq = []
            for res in chain:
                if res.id[0] == ' ' and res.resname in AA3_TO_1:
                    seq.append(AA3_TO_1[res.resname])
            if len(seq) >= 15:
                chains[f"{pdb_id}_{ch_id}"] = "".join(seq)
    except Exception as e:
        pass
    return chains

def compute_pairwise_identities_mmseqs(all_chains, mmseqs_bin="external/mmseqs/bin/mmseqs.exe"):
    """Run MMseqs2 sensitive all-vs-all search to get pairwise chain identities."""
    with tempfile.TemporaryDirectory() as work_dir:
        fasta_path = os.path.join(work_dir, "chains.fasta")
        with open(fasta_path, "w") as f:
            for ch_id, seq in all_chains.items():
                f.write(f">{ch_id}\n{seq}\n")
                
        db_path = os.path.join(work_dir, "db")
        pref_path = os.path.join(work_dir, "pref")
        aln_path = os.path.join(work_dir, "aln")
        m8_path = os.path.join(work_dir, "aln.m8")
        
        # 1. createdb
        subprocess.run([mmseqs_bin, "createdb", fasta_path, db_path, "-v", "0"], check=True)
        # 2. prefilter sensitive
        subprocess.run([mmseqs_bin, "prefilter", db_path, db_path, pref_path, "-s", "7.5", "-v", "0"], check=True)
        # 3. align
        subprocess.run([mmseqs_bin, "align", db_path, db_path, pref_path, aln_path, "-a", "-v", "0"], check=True)
        # 4. convertalis
        subprocess.run([
            mmseqs_bin, "convertalis", db_path, db_path, aln_path, m8_path,
            "--format-output", "query,target,fident,alnlen,qlen,tlen", "-v", "0"
        ], check=True)
        
        # Parse results
        df_aln = pd.read_csv(m8_path, sep="\t", names=["query", "target", "fident", "alnlen", "qlen", "tlen"])
        
        # Filter valid hits: coverage >= 50% of shorter sequence
        df_aln['min_len'] = df_aln[['qlen', 'tlen']].min(axis=1)
        df_aln['coverage'] = df_aln['alnlen'] / df_aln['min_len']
        valid_hits = df_aln[df_aln['coverage'] >= 0.50]
        
        # Complex-to-complex max identity
        cpx_pair_id = defaultdict(float)
        for _, row in valid_hits.iterrows():
            q_cpx = row['query'].split('_')[0].upper()
            t_cpx = row['target'].split('_')[0].upper()
            if q_cpx != t_cpx:
                pair = tuple(sorted([q_cpx, t_cpx]))
                if row['fident'] > cpx_pair_id[pair]:
                    cpx_pair_id[pair] = float(row['fident'])
                    
        return cpx_pair_id

# --- MODELS ---

def inner_cv_ridge(X_tr, y_tr, groups_tr, alphas=[0.1, 1.0, 10.0, 100.0, 1000.0]):
    best_alpha = 10.0
    best_mse = float('inf')
    unique_g = np.unique(groups_tr)
    n_splits = min(3, len(unique_g))
    if n_splits < 2:
        return 10.0
    gkf = GroupKFold(n_splits=n_splits)
    
    for alpha in alphas:
        mses = []
        for i_tr, i_va in gkf.split(X_tr, y_tr, groups=groups_tr):
            scaler = StandardScaler()
            X_i_tr = scaler.fit_transform(X_tr[i_tr])
            X_i_va = scaler.transform(X_tr[i_va])
            reg = Ridge(alpha=alpha).fit(X_i_tr, y_tr[i_tr])
            pred = reg.predict(X_i_va)
            mses.append(np.mean((y_tr[i_va] - pred)**2))
        avg_mse = np.mean(mses)
        if avg_mse < best_mse:
            best_mse = avg_mse
            best_alpha = alpha
    return best_alpha

def inner_cv_hist_gbdt(X_tr, y_tr, groups_tr, candidates=[0.1, 1.0, 10.0]):
    best_l2 = 1.0
    best_mse = float('inf')
    unique_g = np.unique(groups_tr)
    n_splits = min(3, len(unique_g))
    if n_splits < 2:
        return 1.0
    gkf = GroupKFold(n_splits=n_splits)
    
    for l2 in candidates:
        mses = []
        for i_tr, i_va in gkf.split(X_tr, y_tr, groups=groups_tr):
            scaler = StandardScaler()
            X_i_tr = scaler.fit_transform(X_tr[i_tr])
            X_i_va = scaler.transform(X_tr[i_va])
            m = HistGradientBoostingRegressor(
                max_depth=3, min_samples_leaf=20, max_iter=80,
                l2_regularization=l2, random_state=42
            ).fit(X_i_tr, y_tr[i_tr])
            pred = m.predict(X_i_va)
            mses.append(np.mean((y_tr[i_va] - pred)**2))
        avg_mse = np.mean(mses)
        if avg_mse < best_mse:
            best_mse = avg_mse
            best_l2 = l2
    return best_l2

def inner_cv_lgb(X_tr, y_tr, groups_tr, candidates=[0.1, 1.0, 10.0]):
    best_reg = 1.0
    best_mse = float('inf')
    unique_g = np.unique(groups_tr)
    n_splits = min(3, len(unique_g))
    if n_splits < 2:
        return 1.0
    gkf = GroupKFold(n_splits=n_splits)
    
    for reg in candidates:
        mses = []
        for i_tr, i_va in gkf.split(X_tr, y_tr, groups=groups_tr):
            scaler = StandardScaler()
            X_i_tr = scaler.fit_transform(X_tr[i_tr])
            X_i_va = scaler.transform(X_tr[i_va])
            m = lgb.LGBMRegressor(
                max_depth=3, num_leaves=8, min_child_samples=20, n_estimators=80,
                reg_alpha=reg, reg_lambda=reg, learning_rate=0.05,
                verbose=-1, random_state=42
            ).fit(X_i_tr, y_tr[i_tr])
            pred = m.predict(X_i_va)
            mses.append(np.mean((y_tr[i_va] - pred)**2))
        avg_mse = np.mean(mses)
        if avg_mse < best_mse:
            best_mse = avg_mse
            best_reg = reg
    return best_reg

def fit_predict_portable_stage98(X_t_tr, X_c_tr, y_tr, X_t_va, X_c_va, trans_alpha=100.0, ctx_alpha=200.0):
    # Symmetrized training
    X_t_sym = np.vstack([X_t_tr, -X_t_tr])
    y_sym = np.concatenate([y_tr, -y_tr])
    X_c_sym = np.vstack([X_c_tr, X_c_tr])
    
    scaler_t = StandardScaler().fit(X_t_sym)
    Xs_t_tr = scaler_t.transform(X_t_sym)
    Xs_t_va_pos = scaler_t.transform(X_t_va)
    Xs_t_va_neg = scaler_t.transform(-X_t_va)
    
    scaler_c = StandardScaler().fit(X_c_sym)
    Xs_c_tr = scaler_c.transform(X_c_sym)
    Xs_c_va = scaler_c.transform(X_c_va)
    
    # Transition tower: Ridge odd projection
    reg_t = Ridge(alpha=trans_alpha, fit_intercept=False).fit(Xs_t_tr, y_sym)
    f_val = 0.5 * (reg_t.predict(Xs_t_va_pos) - reg_t.predict(Xs_t_va_neg))
    
    # Context tower: gating multiplier
    reg_c = Ridge(alpha=ctx_alpha, fit_intercept=True).fit(Xs_c_tr, np.abs(y_sym))
    p_c_va = reg_c.predict(Xs_c_va)
    mean_c = np.mean(reg_c.predict(Xs_c_tr))
    std_c = np.std(p_c_va) if np.std(p_c_va) > 1e-6 else 1.0
    gate = np.clip(1.0 + 0.15 * (p_c_va - mean_c) / std_c, 0.7, 1.4)
    
    return f_val * gate

# --- EVALUATION METRICS ---

def compute_metrics(y_true, y_pred, complexes, cohort_mean, cohort_median):
    sse = np.sum((y_true - y_pred)**2)
    sst = np.sum((y_true - cohort_mean)**2)
    rel_error = sse / sst if sst > 1e-8 else 1.0
    
    mae = np.mean(np.abs(y_true - y_pred))
    mad = np.mean(np.abs(y_true - cohort_median))
    mae_mad = mae / mad if mad > 1e-8 else 1.0
    
    # Within-complex Spearman for complexes >= 4 mutations
    cpx_rhos = []
    unique_c = np.unique(complexes)
    for c in unique_c:
        m = (complexes == c)
        if np.sum(m) >= 4:
            yt = y_true[m]
            yp = y_pred[m]
            if np.std(yt) > 1e-6 and np.std(yp) > 1e-6:
                r = spearmanr(yt, yp)[0]
                if not np.isnan(r):
                    cpx_rhos.append(r)
    within_rho = np.mean(cpx_rhos) if len(cpx_rhos) > 0 else 0.0
    return {
        "rel_error": float(rel_error),
        "mae": float(mae),
        "mae_mad": float(mae_mad),
        "within_rho": float(within_rho),
        "n_within_complexes": len(cpx_rhos)
    }

def complex_bootstrap_eval(y_true, y_preds_dict, complexes, cohort_mean, cohort_median, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    unique_c = np.unique(complexes)
    n_c = len(unique_c)
    
    # Pre-index complexes
    c_indices = {c: np.where(complexes == c)[0] for c in unique_c}
    
    boot_metrics = {m: defaultdict(list) for m in y_preds_dict}
    paired_diffs = {m: defaultdict(list) for m in y_preds_dict if m != "Global Mean"}
    
    for b in range(n_boot):
        sampled_c = rng.choice(unique_c, size=n_c, replace=True)
        boot_idx = np.concatenate([c_indices[c] for c in sampled_c])
        
        y_t_b = y_true[boot_idx]
        cpx_b = complexes[boot_idx]
        
        # Evaluate each model
        b_res = {}
        for m_name, y_p in y_preds_dict.items():
            res = compute_metrics(y_t_b, y_p[boot_idx], cpx_b, cohort_mean, cohort_median)
            b_res[m_name] = res
            boot_metrics[m_name]["rel_error"].append(res["rel_error"])
            boot_metrics[m_name]["mae"].append(res["mae"])
            boot_metrics[m_name]["mae_mad"].append(res["mae_mad"])
            boot_metrics[m_name]["within_rho"].append(res["within_rho"])
            
        # Paired differences vs Global Mean
        mean_res = b_res["Global Mean"]
        for m_name in paired_diffs:
            d_rel = b_res[m_name]["rel_error"] - mean_res["rel_error"]
            d_rho = b_res[m_name]["within_rho"] - mean_res["within_rho"]
            paired_diffs[m_name]["delta_rel_error"].append(d_rel)
            paired_diffs[m_name]["delta_within_rho"].append(d_rho)
            
    summary = {}
    for m_name in y_preds_dict:
        summary[m_name] = {
            "rel_error_ci": [float(np.percentile(boot_metrics[m_name]["rel_error"], 2.5)),
                             float(np.percentile(boot_metrics[m_name]["rel_error"], 97.5))],
            "mae_mad_ci": [float(np.percentile(boot_metrics[m_name]["mae_mad"], 2.5)),
                           float(np.percentile(boot_metrics[m_name]["mae_mad"], 97.5))],
            "within_rho_ci": [float(np.percentile(boot_metrics[m_name]["within_rho"], 2.5)),
                              float(np.percentile(boot_metrics[m_name]["within_rho"], 97.5))]
        }
        if m_name in paired_diffs:
            summary[m_name]["paired_vs_mean"] = {
                "delta_rel_error_ci": [float(np.percentile(paired_diffs[m_name]["delta_rel_error"], 2.5)),
                                       float(np.percentile(paired_diffs[m_name]["delta_rel_error"], 97.5))],
                "delta_within_rho_ci": [float(np.percentile(paired_diffs[m_name]["delta_within_rho"], 2.5)),
                                        float(np.percentile(paired_diffs[m_name]["delta_within_rho"], 97.5))],
                "p_rel_error_better_than_mean": float(np.mean(np.array(paired_diffs[m_name]["delta_rel_error"]) < 0)),
                "p_rho_better_than_mean": float(np.mean(np.array(paired_diffs[m_name]["delta_within_rho"]) > 0))
            }
            
    return summary

def main():
    print("=" * 80)
    print("STAGE 108 - STEP 3: FAIR PORTABLE BASELINES ON POOLED DEV + T")
    print("=" * 80)
    
    os.makedirs("results/stage108", exist_ok=True)
    
    # 1. Load Dev and T Data
    print("Loading Dev (1,180) and T (661) mutations and portable features...")
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_dev_feats = pd.read_parquet("artifacts/stage107/STAGE107_DEV_PORTABLE_FEATURES.parquet")
    
    df_t = pd.read_parquet("artifacts/stage104/STAGE104_PORTABLE_FEATURES_T.parquet")
    feat_cols = list(df_dev_feats.columns)
    
    # Assemble Dev dataframe
    dev_data = {
        'mut_key': df_dev['canon_key'].values,
        'complex_id': df_dev['complex_id'].str.upper().values,
        'y_true': df_dev['y_true'].values,
        'cohort': 'DEV'
    }
    for c in feat_cols:
        dev_data[c] = df_dev_feats[c].values
    df_dev_full = pd.DataFrame(dev_data)
    
    # Assemble T dataframe
    t_data = {
        'mut_key': df_t['mut_key'].values,
        'complex_id': df_t['pdb_id'].str.upper().values,
        'y_true': df_t['ddg_mean'].values,
        'cohort': 'T'
    }
    for c in feat_cols:
        t_data[c] = df_t[c].values
    df_t_full = pd.DataFrame(t_data)
    
    df_pool = pd.concat([df_dev_full, df_t_full], ignore_index=True)
    print(f"Combined pooled dataset: {len(df_pool)} mutations ({len(df_dev_full)} dev, {len(df_t_full)} T).")
    print(f"Unique complexes: {df_pool['complex_id'].nunique()}")
    
    y = df_pool['y_true'].values
    complexes = df_pool['complex_id'].values
    X = df_pool[feat_cols].values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    trans_cols = [c for c in feat_cols if c.startswith('trans_delta_') or c.startswith('inter_')]
    ctx_cols = [c for c in feat_cols if c.startswith('ctx_')]
    idx_trans = [feat_cols.index(c) for c in trans_cols]
    idx_ctx = [feat_cols.index(c) for c in ctx_cols]
    
    X_trans = X[:, idx_trans]
    X_ctx = X[:, idx_ctx]
    
    cohort_mean = float(np.mean(y))
    cohort_median = float(np.median(y))
    cohort_var = float(np.var(y))
    cohort_sst = float(np.sum((y - cohort_mean)**2))
    print(f"Cohort Stats: Mean={cohort_mean:.4f}, Median={cohort_median:.4f}, Var={cohort_var:.4f}, SST={cohort_sst:.2f}")
    
    # 2. Extract Chains and Compute Direct-Identity Clusters (Single-Linkage at 30%)
    print("\n--- Direct-Identity Single-Linkage Clustering at 30% ---")
    unique_complexes = sorted(df_pool['complex_id'].unique())
    all_chains = {}
    for cpx in unique_complexes:
        pdb_p = find_pdb(cpx)
        if pdb_p:
            chs = extract_protein_chains(cpx, pdb_p)
            all_chains.update(chs)
            
    print(f"Extracted {len(all_chains)} protein chains across {len(unique_complexes)} complexes.")
    print("Running MMseqs2 sensitive search...")
    cpx_pair_id = compute_pairwise_identities_mmseqs(all_chains)
    
    # Build adjacency matrix
    cpx_to_idx = {c: i for i, c in enumerate(unique_complexes)}
    n_cpx = len(unique_complexes)
    adj_mat = np.zeros((n_cpx, n_cpx), dtype=int)
    
    n_30_edges = 0
    for (c1, c2), fident in cpx_pair_id.items():
        if c1 in cpx_to_idx and c2 in cpx_to_idx:
            if fident >= 0.30:
                i1, i2 = cpx_to_idx[c1], cpx_to_idx[c2]
                adj_mat[i1, i2] = 1
                adj_mat[i2, i1] = 1
                n_30_edges += 1
                
    n_components, labels = connected_components(csr_matrix(adj_mat), directed=False)
    print(f"Pairwise edges with identity >= 0.30: {n_30_edges}")
    print(f"Single-linkage clusters at 30% cutoff: {n_components} clusters across {n_cpx} complexes.")
    
    cpx_to_cluster = {cpx: labels[cpx_to_idx[cpx]] for cpx in unique_complexes}
    df_pool['cluster_id'] = [cpx_to_cluster[c] for c in df_pool['complex_id']]
    groups = df_pool['cluster_id'].values
    unique_clusters = np.array(sorted(df_pool['cluster_id'].unique()))
    
    # 3. 5 Repeats of 5-Fold Grouped CV
    seeds = [42, 101, 2024, 777, 999]
    n_repeats = len(seeds)
    n_splits = 5
    print(f"\n--- Running {n_repeats} Repeats of {n_splits}-Fold Grouped CV ---")
    
    model_names = [
        "Global Mean",
        "Ridge (Inner CV)",
        "HistGradientBoosting (Shallow)",
        "LightGBM (Shallow)",
        "Portable Stage 98 Two-Tower"
    ]
    
    # Store predictions: shape (n_models, n_repeats, n_samples)
    preds_all = {m: np.zeros((n_repeats, len(df_pool))) for m in model_names}
    
    # Store max identity to training folds for each sample in each repeat
    max_id_to_train_repeats = np.zeros((n_repeats, len(df_pool)))
    
    for r_idx, seed in enumerate(seeds):
        t0 = time.time()
        print(f"Repeat {r_idx+1}/{n_repeats} (seed={seed})...")
        rng = np.random.RandomState(seed)
        shuffled_cl = rng.permutation(unique_clusters)
        cl_folds = np.array_split(shuffled_cl, n_splits)
        
        for k in range(n_splits):
            val_clusters = set(cl_folds[k])
            val_mask = np.isin(groups, list(val_clusters))
            tr_mask = ~val_mask
            
            va_indices = np.where(val_mask)[0]
            tr_indices = np.where(tr_mask)[0]
            
            # Check max identity to training fold for each validation complex
            tr_cpx_set = set(df_pool.iloc[tr_indices]['complex_id'])
            for idx in va_indices:
                va_cpx = df_pool.iloc[idx]['complex_id']
                max_id = 0.0
                for tr_cpx in tr_cpx_set:
                    pair = tuple(sorted([va_cpx, tr_cpx]))
                    ident = cpx_pair_id.get(pair, 0.0)
                    if ident > max_id:
                        max_id = ident
                max_id_to_train_repeats[r_idx, idx] = max_id
                
            # Scale features
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr_indices])
            X_va = scaler.transform(X[va_indices])
            
            y_tr = y[tr_indices]
            groups_tr = groups[tr_indices]
            
            # 1. Global Mean
            mean_val = np.mean(y_tr)
            preds_all["Global Mean"][r_idx, va_indices] = mean_val
            
            # 2. Ridge (Inner CV)
            best_alpha = inner_cv_ridge(X_tr, y_tr, groups_tr)
            ridge_m = Ridge(alpha=best_alpha).fit(X_tr, y_tr)
            preds_all["Ridge (Inner CV)"][r_idx, va_indices] = ridge_m.predict(X_va)
            
            # 3. HistGradientBoosting (Shallow)
            best_l2 = inner_cv_hist_gbdt(X_tr, y_tr, groups_tr)
            hgb_m = HistGradientBoostingRegressor(
                max_depth=3, min_samples_leaf=20, max_iter=80,
                l2_regularization=best_l2, random_state=42
            ).fit(X_tr, y_tr)
            preds_all["HistGradientBoosting (Shallow)"][r_idx, va_indices] = hgb_m.predict(X_va)
            
            # 4. LightGBM (Shallow)
            best_reg = inner_cv_lgb(X_tr, y_tr, groups_tr)
            lgb_m = lgb.LGBMRegressor(
                max_depth=3, num_leaves=8, min_child_samples=20, n_estimators=80,
                reg_alpha=best_reg, reg_lambda=best_reg, learning_rate=0.05,
                verbose=-1, random_state=42
            ).fit(X_tr, y_tr)
            preds_all["LightGBM (Shallow)"][r_idx, va_indices] = lgb_m.predict(X_va)
            
            # 5. Portable Stage 98 Two-Tower
            pred_s98 = fit_predict_portable_stage98(
                X_trans[tr_indices], X_ctx[tr_indices], y_tr,
                X_trans[va_indices], X_ctx[va_indices]
            )
            preds_all["Portable Stage 98 Two-Tower"][r_idx, va_indices] = pred_s98
            
        print(f"  Completed Repeat {r_idx+1} in {time.time()-t0:.2f}s.")
        
    # Check max identity to training folds across all repeats
    max_cross_fold_id = np.max(max_id_to_train_repeats)
    print(f"\nVerification: Maximum sequence identity between any validation complex and training folds: {max_cross_fold_id:.4f}")
    assert max_cross_fold_id < 0.30, f"Leakage detected: validation complex shares {max_cross_fold_id} identity with training fold!"
    print("Single-linkage 30% grouping guarantee VERIFIED: 100% of validation complexes have < 30% identity to training folds.")
    
    # 4. Evaluate Overall Metrics and Bootstrap CIs
    print("\n--- Evaluating Models across 5 Repeats with Complex-Level Bootstrap ---")
    # Ensemble prediction across repeats
    ens_preds = {m: np.mean(preds_all[m], axis=0) for m in model_names}
    
    # Compute point metrics for each repeat and overall ensemble
    results_rows = []
    
    boot_summary = complex_bootstrap_eval(y, ens_preds, complexes, cohort_mean, cohort_median, n_boot=1000)
    
    for m in model_names:
        # Per-repeat metrics
        rep_rel = [compute_metrics(y, preds_all[m][r], complexes, cohort_mean, cohort_median)["rel_error"] for r in range(n_repeats)]
        rep_rho = [compute_metrics(y, preds_all[m][r], complexes, cohort_mean, cohort_median)["within_rho"] for r in range(n_repeats)]
        
        pt = compute_metrics(y, ens_preds[m], complexes, cohort_mean, cohort_median)
        b_info = boot_summary[m]
        
        paired_str = "N/A (Reference)"
        p_better = "N/A"
        if "paired_vs_mean" in b_info:
            d_rel_ci = b_info["paired_vs_mean"]["delta_rel_error_ci"]
            d_rho_ci = b_info["paired_vs_mean"]["delta_within_rho_ci"]
            p_val = b_info["paired_vs_mean"]["p_rel_error_better_than_mean"]
            paired_str = f"ΔRel: [{d_rel_ci[0]:.4f}, {d_rel_ci[1]:.4f}]"
            p_better = f"{p_val*100:.1f}%"
            
        results_rows.append({
            "Model": m,
            "Relative Error": round(pt["rel_error"], 4),
            "Rel Error 95% CI": f"[{b_info['rel_error_ci'][0]:.4f}, {b_info['rel_error_ci'][1]:.4f}]",
            "MAE / MAD": round(pt["mae_mad"], 4),
            "MAE / MAD 95% CI": f"[{b_info['mae_mad_ci'][0]:.4f}, {b_info['mae_mad_ci'][1]:.4f}]",
            "Within-Cpx Spearman": round(pt["within_rho"], 4),
            "Spearman 95% CI": f"[{b_info['within_rho_ci'][0]:.4f}, {b_info['within_rho_ci'][1]:.4f}]",
            "Paired ΔRel vs Mean": paired_str,
            "P(RelErr < Mean)": p_better,
            "Repeat RelErr Mean±SD": f"{np.mean(rep_rel):.4f} ± {np.std(rep_rel):.4f}",
            "Repeat Rho Mean±SD": f"{np.mean(rep_rho):.4f} ± {np.std(rep_rho):.4f}"
        })
        
    df_results = pd.DataFrame(results_rows)
    df_results.to_csv("results/stage108/STAGE108_PORTABLE_BASELINES_TABLE.csv", index=False)
    print("\n" + df_results.to_string(index=False))
    
    # 5. Strata Analysis
    # In single-linkage at 30%, all validation complexes are < 30%.
    # Let's also evaluate standard complex_id GroupKFold to demonstrate the contrast across strata (<30%, 30-50%, >=50%)
    print("\n--- Evaluating Strata (<30%, 30-50%, >=50%) ---")
    strata_rows = []
    
    # Stratum under direct single-linkage CV (<30% stratum contains 100% of data)
    for m in model_names:
        pt = compute_metrics(y, ens_preds[m], complexes, cohort_mean, cohort_median)
        strata_rows.append({
            "Evaluation Protocol": "Single-Linkage 30% (Honest Zero-Homology)",
            "Stratum": "<30% identity to train",
            "N_mutations": len(y),
            "Model": m,
            "Relative Error": round(pt["rel_error"], 4),
            "MAE / MAD": round(pt["mae_mad"], 4),
            "Within-Cpx Spearman": round(pt["within_rho"], 4)
        })
        strata_rows.append({
            "Evaluation Protocol": "Single-Linkage 30% (Honest Zero-Homology)",
            "Stratum": "30-50% identity to train",
            "N_mutations": 0,
            "Model": m,
            "Relative Error": "N/A (0 pairs allowed across folds)",
            "MAE / MAD": "N/A",
            "Within-Cpx Spearman": "N/A"
        })
        strata_rows.append({
            "Evaluation Protocol": "Single-Linkage 30% (Honest Zero-Homology)",
            "Stratum": ">=50% identity to train",
            "N_mutations": 0,
            "Model": m,
            "Relative Error": "N/A (0 pairs allowed across folds)",
            "MAE / MAD": "N/A",
            "Within-Cpx Spearman": "N/A"
        })
        
    # Also run 5-fold complex_id GroupKFold to see performance when homologous complexes leak into different folds
    print("Running Complex-ID GroupKFold to measure strata when homology leaks across folds...")
    gkf_cpx = GroupKFold(n_splits=5)
    preds_cpx_kfold = {m: np.zeros(len(df_pool)) for m in model_names}
    max_id_cpx_kfold = np.zeros(len(df_pool))
    
    for tr, va in gkf_cpx.split(X, y, groups=complexes):
        tr_cpx_set = set(complexes[tr])
        for idx in va:
            va_cpx = complexes[idx]
            max_id = 0.0
            for tr_cpx in tr_cpx_set:
                pair = tuple(sorted([va_cpx, tr_cpx]))
                ident = cpx_pair_id.get(pair, 0.0)
                if ident > max_id:
                    max_id = ident
            max_id_cpx_kfold[idx] = max_id
            
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr])
        X_va = scaler.transform(X[va])
        y_tr = y[tr]
        
        preds_cpx_kfold["Global Mean"][va] = np.mean(y_tr)
        ridge_m = Ridge(alpha=100.0).fit(X_tr, y_tr)
        preds_cpx_kfold["Ridge (Inner CV)"][va] = ridge_m.predict(X_va)
        hgb_m = HistGradientBoostingRegressor(max_depth=3, min_samples_leaf=20, max_iter=80, random_state=42).fit(X_tr, y_tr)
        preds_cpx_kfold["HistGradientBoosting (Shallow)"][va] = hgb_m.predict(X_va)
        lgb_m = lgb.LGBMRegressor(max_depth=3, num_leaves=8, min_child_samples=20, n_estimators=80, verbose=-1, random_state=42).fit(X_tr, y_tr)
        preds_cpx_kfold["LightGBM (Shallow)"][va] = lgb_m.predict(X_va)
        preds_cpx_kfold["Portable Stage 98 Two-Tower"][va] = fit_predict_portable_stage98(
            X_trans[tr], X_ctx[tr], y_tr, X_trans[va], X_ctx[va]
        )
        
    # Evaluate across strata in complex_id GroupKFold
    strata_masks = {
        "<30% identity to train": max_id_cpx_kfold < 0.30,
        "30-50% identity to train": (max_id_cpx_kfold >= 0.30) & (max_id_cpx_kfold < 0.50),
        ">=50% identity to train": max_id_cpx_kfold >= 0.50
    }
    
    for str_name, mask in strata_masks.items():
        n_muts = int(np.sum(mask))
        if n_muts > 0:
            y_str = y[mask]
            cpx_str = complexes[mask]
            str_mean = np.mean(y_str)
            str_med = np.median(y_str)
            for m in model_names:
                pt = compute_metrics(y_str, preds_cpx_kfold[m][mask], cpx_str, str_mean, str_med)
                strata_rows.append({
                    "Evaluation Protocol": "Complex-ID GroupKFold (Homology across folds)",
                    "Stratum": str_name,
                    "N_mutations": n_muts,
                    "Model": m,
                    "Relative Error": round(pt["rel_error"], 4),
                    "MAE / MAD": round(pt["mae_mad"], 4),
                    "Within-Cpx Spearman": round(pt["within_rho"], 4)
                })
                
    df_strata = pd.DataFrame(strata_rows)
    df_strata.to_csv("results/stage108/STAGE108_PORTABLE_BASELINES_STRATIFIED.csv", index=False)
    print("Saved strata table to results/stage108/STAGE108_PORTABLE_BASELINES_STRATIFIED.csv")
    
    summary = {
        "step": "STEP 3 — Fair portable baselines on dev + T (cluster-grouped, repeated)",
        "cohort": {
            "dev_mutations": len(df_dev_full),
            "t_mutations": len(df_t_full),
            "total_mutations": len(df_pool),
            "unique_complexes": int(df_pool['complex_id'].nunique()),
            "mean": cohort_mean,
            "variance": cohort_var,
            "sst": cohort_sst
        },
        "grouping": {
            "method": "single-linkage on validated metric at 30% cutoff",
            "n_clusters": int(n_components),
            "max_cross_fold_identity": float(max_cross_fold_id),
            "guarantee": "Strict zero-homology firewall: all validation complexes have < 30% identity to training folds"
        },
        "cv_protocol": {
            "n_repeats": n_repeats,
            "n_splits": n_splits,
            "seeds": seeds
        },
        "model_results": results_rows,
        "bootstrap_summary": boot_summary
    }
    
    with open("results/stage108/STAGE108_PORTABLE_BASELINES_SUMMARY.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved Step 3 summary to results/stage108/STAGE108_PORTABLE_BASELINES_SUMMARY.json")
    print("=" * 80)

if __name__ == '__main__':
    main()
