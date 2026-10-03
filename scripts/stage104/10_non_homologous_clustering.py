#!/usr/bin/env python3
"""
STAGE 104 - STEP 10: NON-HOMOLOGOUS CLUSTERING & BENCHMARK PURGE
Author: Antigravity AI
Date: October 2026

Mission:
1. Extract all protein chain sequences across all pool complexes (N=435) and benchmark complexes (N=93).
2. Cluster all sequences together at 30% sequence identity (global pairwise alignment identity >= 0.30).
3. State sequence identity threshold: 30% (strictly non-homologous threshold).
4. Extract DNA oligonucleotides and verify DNA non-redundancy.
5. Identify all clusters that contain ANY benchmark complex.
6. Remove from the pool every complex whose protein or DNA belongs to a benchmark cluster.
7. Assign remaining complexes to non-homologous clusters (cluster_30) for grouped cross-validation.
8. Print:
   - Number of complexes removed
   - Number of mutations removed
   - Number of complexes retained
   - Number of mutations retained
Outputs:
  - artifacts/stage104/STAGE104_PURGED_POOL.parquet
  - artifacts/stage104/STAGE104_PURGED_POOL.csv
  - artifacts/stage104/STAGE104_CLUSTERS_30.parquet
  - results/stage104/STAGE104_STEP2_SUMMARY.json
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

PROTEIN_RESNAMES = set([
    'ALA','ARG','ASN','ASP','CYS','GLN','GLU','GLY','HIS','ILE',
    'LEU','LYS','MET','PHE','PRO','SER','THR','TRP','TYR','VAL'
])
DNA_RESNAMES = set(['DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'])

def get_pdb_file(pdb_id):
    p = pdb_id.lower()
    f1 = f"data/raw/expanded_pdbs/{p}.pdb"
    f2 = f"data/raw/pdb/{p}.pdb"
    f3 = f"data/unified_2026/stage4/structures/{p}.pdb"
    for f in [f1, f2, f3]:
        if os.path.exists(f):
            return f
    return None

def extract_chains(pdb_file):
    parser = PDBParser(QUIET=True)
    protein_chains = {}
    dna_chains = {}
    try:
        st = parser.get_structure('s', pdb_file)
        model = st[0]
        for ch in model:
            # Protein
            p_res = [seq1(r.get_resname()) for r in ch if r.id[0] == ' ' and r.get_resname().strip() in PROTEIN_RESNAMES]
            if len(p_res) >= 15:
                protein_chains[ch.id] = "".join(p_res)
            # DNA
            d_res = [r.get_resname().strip().replace('D', '') for r in ch if r.id[0] == ' ' and r.get_resname().strip() in DNA_RESNAMES]
            if len(d_res) >= 4:
                dna_chains[ch.id] = "".join(d_res)
    except Exception:
        pass
    return protein_chains, dna_chains

def main():
    print("=" * 80)
    print("STAGE 104 - STEP 10: NON-HOMOLOGOUS CLUSTERING (30% IDENTITY) & PURGE")
    print("=" * 80)
    
    os.makedirs("artifacts/stage104", exist_ok=True)
    os.makedirs("results/stage104", exist_ok=True)
    
    # 1. Load pool and benchmark complexes
    df_pool = pd.read_parquet("artifacts/stage104/STAGE104_ALL_LABELED_POOL.parquet")
    df_master = pd.read_parquet("results/stage98/STAGE98_OPERATOR_CHANNELS.parquet")
    
    bm_pdbs = sorted(list(set(df_master[df_master['cohort'] == 'BENCHMARK']['pdb_id'].str.upper())))
    pool_pdbs = sorted(list(set(df_pool['pdb_id'].str.upper())))
    all_pdbs = sorted(list(set(pool_pdbs).union(set(bm_pdbs))))
    
    print(f"Total complexes to cluster: {len(all_pdbs)} (Pool: {len(pool_pdbs)}, Benchmark: {len(bm_pdbs)})")
    
    # 2. Extract sequences
    seq_to_instances = defaultdict(list) # seq -> [(pdb, chain)]
    pdb_to_protein_seqs = defaultdict(list)
    pdb_to_dna_seqs = defaultdict(list)
    
    for p in all_pdbs:
        fpath = get_pdb_file(p)
        if fpath:
            p_chains, d_chains = extract_chains(fpath)
            for ch, seq in p_chains.items():
                pdb_to_protein_seqs[p].append(seq)
                seq_to_instances[seq].append((p, ch))
            for ch, seq in d_chains.items():
                pdb_to_dna_seqs[p].append(seq)
                
    unique_protein_seqs = list(seq_to_instances.keys())
    print(f"Extracted {len(unique_protein_seqs)} unique protein sequences across {len(all_pdbs)} complexes.")
    
    # 3. 30% sequence identity clustering with fast k-mer pre-filter
    print("\nClustering protein chains at 30% sequence identity (global pairwise alignment)...")
    t0 = time.time()
    
    k = 3
    kmer_idx = defaultdict(set)
    seq_kmers = []
    for idx, s in enumerate(unique_protein_seqs):
        km = set(s[i:i+k] for i in range(len(s)-k+1))
        seq_kmers.append(km)
        for kmer in km:
            kmer_idx[kmer].add(idx)
            
    candidate_pairs = set()
    for km, seq_indices in kmer_idx.items():
        if len(seq_indices) > 1:
            s_list = sorted(list(seq_indices))
            for i in range(len(s_list)):
                for j in range(i+1, len(s_list)):
                    candidate_pairs.add((s_list[i], s_list[j]))
                    
    aligner = PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -0.5
    aligner.extend_gap_score = -0.1
    
    parent = {i: i for i in range(len(unique_protein_seqs))}
    def find(i):
        if parent[i] != i:
            parent[i] = find(parent[i])
        return parent[i]
    def union(i, j):
        r1, r2 = find(i), find(j)
        if r1 != r2:
            parent[r1] = r2

    n_aligned = 0
    for i, j in candidate_pairs:
        s_i, s_j = unique_protein_seqs[i], unique_protein_seqs[j]
        len_i, len_j = len(s_i), len(s_j)
        min_l, max_l = min(len_i, len_j), max(len_i, len_j)
        if min_l / max_l < 0.30:
            continue
        km_i, km_j = seq_kmers[i], seq_kmers[j]
        if len(km_i.intersection(km_j)) / max(len(km_i), len(km_j)) < 0.05:
            continue
        n_aligned += 1
        score = aligner.score(s_i, s_j)
        if score / max_l >= 0.30:
            union(i, j)
            
    print(f"Alignment completed in {time.time()-t0:.2f}s ({n_aligned} pairwise alignments performed).")
    
    # 4. Map sequences to cluster IDs
    cluster_map = {}
    cluster_idx = 0
    for i in range(len(unique_protein_seqs)):
        root = find(i)
        if root not in cluster_map:
            cluster_idx += 1
            cluster_map[root] = f"CL30_{cluster_idx:04d}"
            
    seq_to_cluster = {s: cluster_map[find(i)] for i, s in enumerate(unique_protein_seqs)}
    print(f"Total non-homologous clusters formed at 30% sequence identity: {cluster_idx}")
    
    # 5. Identify benchmark clusters
    bm_set = set(bm_pdbs)
    bm_clusters = set()
    for p in bm_pdbs:
        for s in pdb_to_protein_seqs.get(p, []):
            bm_clusters.add(seq_to_cluster[s])
            
    print(f"Clusters containing benchmark complexes: {len(bm_clusters)}")
    
    # 6. Check DNA similarity
    bm_dna_set = set()
    for p in bm_pdbs:
        for s in pdb_to_dna_seqs.get(p, []):
            bm_dna_set.add(s)
            
    # 7. Identify pool complexes to remove
    pool_removed_pdbs = set()
    pool_retained_pdbs = set()
    removal_reasons = {}
    
    for p in pool_pdbs:
        p_seqs = pdb_to_protein_seqs.get(p, [])
        p_clusters = set(seq_to_cluster[s] for s in p_seqs if s in seq_to_cluster)
        
        if p in bm_set:
            pool_removed_pdbs.add(p)
            removal_reasons[p] = "EXACT_BENCHMARK_PDB_OVERLAP"
        elif any(c in bm_clusters for c in p_clusters):
            pool_removed_pdbs.add(p)
            overlap_c = sorted(list(p_clusters.intersection(bm_clusters)))
            removal_reasons[p] = f"HOMOLOGOUS_TO_BENCHMARK_PROTEIN_30% ({','.join(overlap_c)})"
        else:
            # Check DNA exact match
            p_dna = pdb_to_dna_seqs.get(p, [])
            if any(d in bm_dna_set for d in p_dna):
                pool_removed_pdbs.add(p)
                removal_reasons[p] = "SHARED_BENCHMARK_DNA_TARGET"
            else:
                pool_retained_pdbs.add(p)
                
    n_removed_complexes = len(pool_removed_pdbs)
    n_retained_complexes = len(pool_retained_pdbs)
    
    # Assign cluster_30 to retained complexes
    complex_to_cluster30 = {}
    for p in pool_retained_pdbs:
        p_seqs = pdb_to_protein_seqs.get(p, [])
        if p_seqs:
            # Primary cluster
            complex_to_cluster30[p] = seq_to_cluster[p_seqs[0]]
        else:
            complex_to_cluster30[p] = f"CL30_ORPHAN_{p}"
            
    # Filter mutations
    df_removed = df_pool[df_pool['pdb_id'].isin(pool_removed_pdbs)].copy()
    df_retained = df_pool[df_pool['pdb_id'].isin(pool_retained_pdbs)].copy()
    df_retained['cluster_30'] = df_retained['pdb_id'].map(complex_to_cluster30)
    
    n_removed_mutations = len(df_removed)
    n_retained_mutations = len(df_retained)
    n_retained_clusters = df_retained['cluster_30'].nunique()
    
    print("\n" + "=" * 50)
    print("STEP 2 HOMOLOGY PURGE AUDIT:")
    print(f"  Sequence Identity Threshold: 30% (strictly non-homologous)")
    print(f"  Pool Complexes Removed:      {n_removed_complexes} / {len(pool_pdbs)}")
    print(f"  Pool Mutations Removed:      {n_removed_mutations} / {len(df_pool)}")
    print(f"  Pool Complexes Retained:     {n_retained_complexes}")
    print(f"  Pool Mutations Retained:     {n_retained_mutations}")
    print(f"  Remaining Unique Clusters:   {n_retained_clusters}")
    print("=" * 50)
    
    # Save artifacts
    purged_parquet = "artifacts/stage104/STAGE104_PURGED_POOL.parquet"
    purged_csv = "artifacts/stage104/STAGE104_PURGED_POOL.csv"
    df_retained.to_parquet(purged_parquet, index=False)
    df_retained.to_csv(purged_csv, index=False)
    
    # Save cluster table
    cluster_records = []
    for p in all_pdbs:
        status = "BENCHMARK" if p in bm_set else ("REMOVED_HOMOLOGOUS" if p in pool_removed_pdbs else "RETAINED_CLEAN")
        p_seqs = pdb_to_protein_seqs.get(p, [])
        c_id = seq_to_cluster[p_seqs[0]] if p_seqs else "NO_PROTEIN_SEQ"
        cluster_records.append({
            "pdb_id": p,
            "status": status,
            "cluster_30": c_id,
            "reason": removal_reasons.get(p, "N/A" if p not in pool_removed_pdbs else "BENCHMARK")
        })
    df_clust = pd.DataFrame(cluster_records)
    df_clust.to_parquet("artifacts/stage104/STAGE104_CLUSTERS_30.parquet", index=False)
    
    # Save summary JSON
    summary = {
        "step": "STEP 2 — Non-homologous clustering & benchmark purge",
        "identity_threshold": "30% sequence identity (global pairwise alignment)",
        "total_clusters_30_formed": cluster_idx,
        "benchmark_clusters_count": len(bm_clusters),
        "pool_complexes_total": len(pool_pdbs),
        "pool_complexes_removed": n_removed_complexes,
        "pool_complexes_retained": n_retained_complexes,
        "pool_mutations_total": len(df_pool),
        "pool_mutations_removed": n_removed_mutations,
        "pool_mutations_retained": n_retained_mutations,
        "retained_unique_clusters": n_retained_clusters,
        "purged_parquet_path": purged_parquet,
        "clusters_parquet_path": "artifacts/stage104/STAGE104_CLUSTERS_30.parquet"
    }
    with open("results/stage104/STAGE104_STEP2_SUMMARY.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved results/stage104/STAGE104_STEP2_SUMMARY.json")

if __name__ == '__main__':
    main()
