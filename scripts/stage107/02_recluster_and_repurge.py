#!/usr/bin/env python3
"""
STAGE 107 - SCRIPT 02: RECLUSTER AND RE-PURGE (COMPLETE LINKAGE AT 30% IDENTITY)
Author: Antigravity AI
Date: October 2026

Mission (Step 2):
a. Cluster all pool + benchmark protein chains at 30% identity using complete linkage
   on the new metric (scipy.cluster.hierarchy.linkage(..., method='complete'); NOT single linkage).
b. Report: complexes/mutations removed for sharing a cluster with a benchmark complex
   (old: 267/434 complexes), retained counts, and number of clusters.
c. Keep H fixed (same complexes, same SHA-256). Remove from T any complex whose new cluster
   contains an H complex. Report how many.
d. Newly retained complexes that were never in T or H form H2: freeze labels in a separate
   file with its own SHA-256 and a 3-access budget. Do not read H2 labels in this stage.

Outputs:
  - artifacts/stage107/STAGE107_PURGED_POOL_COMPLETE_LINKAGE.parquet
  - artifacts/stage107/STAGE107_PURGED_POOL_COMPLETE_LINKAGE.csv
  - artifacts/stage107/STAGE107_TRAIN_POOL_T_UPDATED.parquet
  - artifacts/stage107/STAGE107_HOLDOUT_H2_UNLABELED.parquet
  - artifacts/stage107/STAGE107_LOCKED_HOLDOUT_H2_LABELS.parquet
  - artifacts/stage107/STAGE107_HOLDOUT_H2_GOVERNANCE.json
  - results/stage107/STAGE107_STEP2_SUMMARY.json
"""

import os
import json
import time
import hashlib
from collections import defaultdict
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from Bio.Align import PairwiseAligner, substitution_matrices
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster

PROTEIN_RESNAMES = set([
    'ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE',
    'LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL'
])

def get_pdb_file(pdb_id):
    p = pdb_id.lower()
    for f in [f"data/raw/expanded_pdbs/{p}.pdb", f"data/raw/pdb/{p}.pdb", f"data/unified_2026/stage4/structures/{p}.pdb"]:
        if os.path.exists(f):
            return f
    return None

def extract_protein_chains(pdb_file):
    parser = PDBParser(QUIET=True)
    chains = {}
    try:
        st = parser.get_structure('s', pdb_file)[0]
        for ch in st:
            p_res = [seq1(r.get_resname()) for r in ch if r.id[0] == ' ' and r.get_resname().strip() in PROTEIN_RESNAMES]
            if len(p_res) >= 15:
                chains[ch.id] = "".join(p_res)
    except Exception:
        pass
    return chains

def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=" * 80)
    print("STAGE 107 - STEP 2: RECLUSTER AND RE-PURGE (COMPLETE LINKAGE)")
    print("=" * 80)
    
    os.makedirs("artifacts/stage107", exist_ok=True)
    os.makedirs("results/stage107", exist_ok=True)
    
    # 1. Load Pool and Benchmark Complexes
    df_pool = pd.read_parquet("artifacts/stage104/STAGE104_ALL_LABELED_POOL.parquet")
    df_master = pd.read_parquet("results/stage98/STAGE98_OPERATOR_CHANNELS.parquet")
    
    bm_pdbs = sorted(list(set(df_master[df_master['cohort'] == 'BENCHMARK']['pdb_id'].str.upper())))
    pool_pdbs = sorted(list(set(df_pool['pdb_id'].str.upper())))
    all_pdbs = sorted(list(set(pool_pdbs).union(set(bm_pdbs))))
    
    print(f"Total complexes: {len(all_pdbs)} (Pool: {len(pool_pdbs)}, Benchmark: {len(bm_pdbs)})")
    
    # 2. Extract Protein Chains
    print("Extracting protein sequences across all complexes...")
    pdb_to_seqs = defaultdict(list)
    seq_to_instances = defaultdict(list)
    
    t0 = time.time()
    for p in all_pdbs:
        f = get_pdb_file(p)
        if f:
            chs = extract_protein_chains(f)
            for ch_id, s in chs.items():
                pdb_to_seqs[p].append(s)
                seq_to_instances[s].append((p, ch_id))
                
    unique_seqs = sorted(list(seq_to_instances.keys()))
    N = len(unique_seqs)
    seq_to_idx = {s: i for i, s in enumerate(unique_seqs)}
    print(f"Extracted {len(seq_to_instances)} unique protein sequences across {len(pdb_to_seqs)} complexes in {time.time()-t0:.2f}s.")
    
    # 3. Pairwise Alignments using New Metric
    print("Computing pairwise alignment distance matrix for complete-linkage clustering...")
    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load('BLOSUM62')
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.mode = 'global'
    
    # Distance matrix: dist = 1.0 - identity
    dist_matrix = np.ones((N, N), dtype=np.float32)
    np.fill_diagonal(dist_matrix, 0.0)
    
    t_aln = time.time()
    n_computed = 0
    for i in range(N):
        s1 = unique_seqs[i]
        len1 = len(s1)
        for j in range(i + 1, N):
            s2 = unique_seqs[j]
            len2 = len(s2)
            min_l, max_l = min(len1, len2), max(len1, len2)
            # Mathematical bound: if min_l / max_l < 0.30, identity cannot reach 0.30 (dist >= 0.70)
            if min_l / max_l < 0.30:
                continue
            sc = aligner.score(s1, s2)
            if sc <= 0:
                continue
            alns = aligner.align(s1, s2)
            aln = alns[0]
            c = aln.counts()
            aln_len = aln.shape[1]
            cov = c.aligned / min_l
            if cov >= 0.50:
                ident = c.identities / aln_len
                dist = max(0.0, 1.0 - ident)
                dist_matrix[i, j] = dist
                dist_matrix[j, i] = dist
            n_computed += 1
            
    print(f"Pairwise alignments computed: {n_computed} in {time.time()-t_aln:.2f}s.")
    
    # 4. Complete Linkage Hierarchical Clustering at 30% identity (threshold = 0.70 distance)
    print("Performing complete-linkage clustering (scipy.cluster.hierarchy.linkage method='complete')...")
    condensed_dist = squareform(dist_matrix, checks=False)
    Z = linkage(condensed_dist, method='complete')
    
    # Threshold t = 0.70 distance corresponds to identity >= 0.30
    cluster_labels = fcluster(Z, t=0.70, criterion='distance')
    n_clusters = int(np.max(cluster_labels))
    print(f"Formed {n_clusters} clusters at 30% sequence identity (threshold distance = 0.70).")
    
    seq_to_cluster = {s: f"CL30_{cluster_labels[i]:04d}" for i, s in enumerate(unique_seqs)}
    
    # Map complexes to clusters
    pdb_to_clusters = defaultdict(set)
    for p, seqs in pdb_to_seqs.items():
        for s in seqs:
            pdb_to_clusters[p].add(seq_to_cluster[s])
            
    # 5. Benchmark Purge
    bm_clusters = set()
    for p in bm_pdbs:
        bm_clusters.update(pdb_to_clusters[p])
        
    print(f"\nBenchmark complexes: {len(bm_pdbs)} touch {len(bm_clusters)} clusters.")
    
    # Classify pool complexes
    purged_pool_pdbs = set()
    retained_pool_pdbs = set()
    
    for p in pool_pdbs:
        if len(pdb_to_clusters[p].intersection(bm_clusters)) > 0:
            purged_pool_pdbs.add(p)
        else:
            retained_pool_pdbs.add(p)
            
    df_purged_muts = df_pool[df_pool['pdb_id'].str.upper().isin(purged_pool_pdbs)]
    df_retained_muts = df_pool[df_pool['pdb_id'].str.upper().isin(retained_pool_pdbs)].copy()
    
    # Assign primary cluster_30 to retained mutations
    def get_primary_cluster(pdb):
        cl = sorted(list(pdb_to_clusters.get(pdb.upper(), {"CL30_UNASSIGNED"})))
        return cl[0]
        
    df_retained_muts['cluster_30'] = df_retained_muts['pdb_id'].apply(get_primary_cluster)
    
    print("\n" + "=" * 50)
    print("BENCHMARK PURGE RESULTS (COMPLETE LINKAGE VS STAGE 104 SINGLE LINKAGE):")
    print(f"  Total pool complexes:              {len(pool_pdbs)}")
    print(f"  Stage 104 (single linkage) purged: 267 complexes, retained 167 complexes")
    print(f"  Stage 107 (complete linkage) purged: {len(purged_pool_pdbs)} complexes ({len(df_purged_muts)} mutations)")
    print(f"  Stage 107 (complete linkage) retained: {len(retained_pool_pdbs)} complexes ({len(df_retained_muts)} mutations)")
    print(f"  Newly retained complexes:          {len(retained_pool_pdbs) - 167} complexes")
    print("=" * 50)
    
    # Save Purged Pool
    df_retained_muts.to_parquet("artifacts/stage107/STAGE107_PURGED_POOL_COMPLETE_LINKAGE.parquet", index=False)
    df_retained_muts.to_csv("artifacts/stage107/STAGE107_PURGED_POOL_COMPLETE_LINKAGE.csv", index=False)
    
    # 6. Keep H Fixed, Check T Overlap with H Clusters
    print("\n[Step 2c] Verifying Holdout H and updating Training Pool T...")
    h_labels_path = "artifacts/stage104/STAGE104_HOLDOUT_H_LABELS.parquet"
    h_unlabeled_path = "artifacts/stage104/STAGE104_HOLDOUT_H_UNLABELED.parquet"
    h_hash = sha256_file(h_labels_path)
    print(f"  Holdout H labels file: {h_labels_path}")
    print(f"  Holdout H SHA-256:     {h_hash}")
    assert h_hash == "0ebb20caa0e389fb5af43ed68db5ea306d75ae7fdcb434f5f0f2ca4ae9498975", "Holdout H labels file was modified!"
    
    df_h_unlabeled = pd.read_parquet(h_unlabeled_path)
    h_pdbs = set(df_h_unlabeled['pdb_id'].str.upper())
    print(f"  Holdout H complexes: {len(h_pdbs)} ({len(df_h_unlabeled)} mutations)")
    
    # Find all clusters touching Holdout H under the new clustering
    h_new_clusters = set()
    for p in h_pdbs:
        h_new_clusters.update(pdb_to_clusters[p])
    print(f"  Holdout H complexes touch {len(h_new_clusters)} new clusters.")
    
    # Load Training Pool T
    t_path = "artifacts/stage104/STAGE104_TRAIN_POOL_T.parquet"
    df_t = pd.read_parquet(t_path)
    t_pdbs = set(df_t['pdb_id'].str.upper())
    print(f"  Original Training Pool T: {len(t_pdbs)} complexes ({len(df_t)} mutations)")
    
    # Check if any complex in T shares a new cluster with an H complex
    t_pdbs_overlapping_h = set()
    for p in t_pdbs:
        if len(pdb_to_clusters[p].intersection(h_new_clusters)) > 0:
            t_pdbs_overlapping_h.add(p)
            
    print(f"  T complexes sharing a new cluster with Holdout H: {len(t_pdbs_overlapping_h)}")
    if len(t_pdbs_overlapping_h) > 0:
        print(f"  Removing from T: {sorted(list(t_pdbs_overlapping_h))}")
        
    df_t_updated = df_t[~df_t['pdb_id'].str.upper().isin(t_pdbs_overlapping_h)].copy().reset_index(drop=True)
    df_t_updated['cluster_30'] = df_t_updated['pdb_id'].apply(get_primary_cluster)
    print(f"  Updated Training Pool T: {df_t_updated['pdb_id'].nunique()} complexes ({len(df_t_updated)} mutations)")
    
    df_t_updated.to_parquet("artifacts/stage107/STAGE107_TRAIN_POOL_T_UPDATED.parquet", index=False)
    print("  Saved updated T to artifacts/stage107/STAGE107_TRAIN_POOL_T_UPDATED.parquet")
    
    # 7. Newly Retained Complexes form Holdout H2
    print("\n[Step 2d] Forming Holdout H2 from newly retained complexes...")
    # Newly retained: in retained_pool_pdbs, but not in original T and not in H
    original_retained = t_pdbs.union(h_pdbs)
    h2_pdbs = retained_pool_pdbs.difference(original_retained)
    print(f"  Newly retained complexes forming H2: {len(h2_pdbs)}")
    
    df_h2_full = df_retained_muts[df_retained_muts['pdb_id'].str.upper().isin(h2_pdbs)].copy().reset_index(drop=True)
    print(f"  H2 mutations: {len(df_h2_full)} across {df_h2_full['pdb_id'].nunique()} complexes")
    
    # Separate unlabeled inputs and locked labels
    # DO NOT READ H2 LABELS!
    df_h2_unlabeled = df_h2_full[['mut_key', 'pdb_id', 'chain_id', 'pos', 'wt', 'mut', 'mutation_type', 'sources', 'cluster_30']].copy()
    df_h2_labels = df_h2_full[['mut_key', 'pdb_id', 'chain_id', 'pos', 'wt', 'mut', 'cluster_30', 'ddg_mean', 'ddg_std', 'n_replicates', 'sources']].copy()
    
    h2_unlabeled_path = "artifacts/stage107/STAGE107_HOLDOUT_H2_UNLABELED.parquet"
    h2_labels_path = "artifacts/stage107/STAGE107_LOCKED_HOLDOUT_H2_LABELS.parquet"
    
    df_h2_unlabeled.to_parquet(h2_unlabeled_path, index=False)
    df_h2_labels.to_parquet(h2_labels_path, index=False)
    
    h2_hash = sha256_file(h2_labels_path)
    print(f"  Holdout H2 unlabeled saved to: {h2_unlabeled_path}")
    print(f"  Holdout H2 labels locked in:   {h2_labels_path}")
    print(f"  Holdout H2 SHA-256:            {h2_hash}")
    
    # Governance for H2
    h2_gov = {
        "holdout": "H2 (Newly Retained Complexes from Complete-Linkage Re-clustering)",
        "file": h2_labels_path,
        "sha256": h2_hash,
        "n_complexes": int(df_h2_full['pdb_id'].nunique()),
        "n_mutations": int(len(df_h2_full)),
        "access_budget": 3,
        "access_count": 0,
        "status": "LOCKED",
        "access_log": []
    }
    with open("artifacts/stage107/STAGE107_HOLDOUT_H2_GOVERNANCE.json", "w") as f:
        json.dump(h2_gov, f, indent=2)
    print("  Initialized Holdout H2 governance: budget=3, access_count=0 (UNREAD)")
    
    # Step 2 Summary
    summary = {
        "step": "STEP 2 - Recluster and Re-purge (Complete Linkage at 30% Identity)",
        "clustering_method": "Complete linkage on BLOSUM62 new metric, threshold distance = 0.70 (30% identity)",
        "total_clusters": n_clusters,
        "benchmark_clusters": len(bm_clusters),
        "pool_complexes_total": len(pool_pdbs),
        "purged_complexes": len(purged_pool_pdbs),
        "purged_mutations": int(len(df_purged_muts)),
        "retained_complexes": len(retained_pool_pdbs),
        "retained_mutations": int(len(df_retained_muts)),
        "old_stage104_purged_complexes": 267,
        "old_stage104_retained_complexes": 167,
        "holdout_h": {
            "n_complexes": len(h_pdbs),
            "n_mutations": len(df_h_unlabeled),
            "sha256": h_hash,
            "clusters_touched": len(h_new_clusters)
        },
        "training_pool_t": {
            "original_complexes": len(t_pdbs),
            "removed_for_h_overlap": len(t_pdbs_overlapping_h),
            "removed_pdbs": sorted(list(t_pdbs_overlapping_h)),
            "updated_complexes": int(df_t_updated['pdb_id'].nunique()),
            "updated_mutations": int(len(df_t_updated))
        },
        "holdout_h2": {
            "n_complexes": int(df_h2_full['pdb_id'].nunique()),
            "n_mutations": int(len(df_h2_full)),
            "sha256": h2_hash,
            "access_budget": 3,
            "access_count": 0
        }
    }
    
    with open("results/stage107/STAGE107_STEP2_SUMMARY.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Step 2 summary to results/stage107/STAGE107_STEP2_SUMMARY.json")
    print("=" * 80)

if __name__ == "__main__":
    main()
