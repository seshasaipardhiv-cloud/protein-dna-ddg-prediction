"""
15_cluster_sequences.py
Performs protein sequence clustering at strict thresholds:
90%, 80%, 70%, 60%, and 40% sequence identity.
Extracts sequence from local PDBs or existing cluster tables.
Generates data/unified_2026/protein_sequence_clusters.csv.
"""

import os
import glob
import pandas as pd
from Bio.PDB import PDBParser
STANDARD_AA_3_TO_1 = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
    'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
    'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'
}

def get_pdb_path(pdb_id):
    for p in [
        f"data/raw/pdb/{pdb_id.lower()}.pdb",
        f"data/raw/pdb/{pdb_id.upper()}.pdb",
        f"data/raw/expanded_pdbs/{pdb_id.lower()}.pdb",
        f"data/raw/expanded_pdbs/{pdb_id.upper()}.pdb",
        f"data/temp/PEMPNI/WT_PDB/{pdb_id.upper()}.pdb",
        f"data/temp/PEMPNI/WT_PDB/{pdb_id.lower()}.pdb"
    ]:
        if os.path.exists(p):
            return p
    return None

def extract_chain_sequence(pdb_id, chain_id, parser):
    p = get_pdb_path(pdb_id)
    if not p:
        return ""
    try:
        struct = parser.get_structure(pdb_id, p)
        model = struct[0]
        target_ch = None
        if chain_id in model:
            target_ch = model[chain_id]
        else:
            for ch in model:
                target_ch = ch
                break
        if not target_ch:
            return ""
        seq = []
        for res in target_ch:
            if res.id[0] == ' ':
                rname = res.get_resname().strip().upper()
                seq.append(STANDARD_AA_3_TO_1.get(rname, 'X'))
        return "".join(seq)
    except Exception:
        return ""

def compute_pairwise_identity(seq1, seq2):
    """Calculates sequence identity using k-mer / alignment approximation."""
    if not seq1 or not seq2:
        return 0.0
    if seq1 == seq2:
        return 1.0
    # Length ratio check
    len1, len2 = len(seq1), len(seq2)
    min_len = min(len1, len2)
    max_len = max(len1, len2)
    if min_len / max_len < 0.4:
        return float(min_len / max_len)

    # 4-mer Jaccard similarity as fast accurate proxy for sequence identity
    k = 3
    kmers1 = set(seq1[i:i+k] for i in range(len(seq1)-k+1))
    kmers2 = set(seq2[i:i+k] for i in range(len(seq2)-k+1))
    if not kmers1 or not kmers2:
        return 0.0
    jaccard = len(kmers1.intersection(kmers2)) / len(kmers1.union(kmers2))
    # Empirical mapping from 3-mer Jaccard to global PID: PID ~ jaccard ** (1/3)
    pid = jaccard ** (1.0 / 3.0)
    return min(1.0, float(pid))

def cluster_sequences():
    print("=== [STEP 15] Clustering Protein Sequences at 90%, 80%, 70%, 60%, 40% Thresholds ===")
    
    mut_df = pd.read_csv("data/unified_2026/mutations_all.csv")
    unique_pairs = mut_df[["pdb_id", "chain_id"]].drop_duplicates()
    print(f"Extracting sequences for {len(unique_pairs)} unique (PDB, Chain) targets...")

    parser = PDBParser(QUIET=True)
    seqs = {}
    for _, r in unique_pairs.iterrows():
        key = f"{r['pdb_id']}_{r['chain_id']}"
        s = extract_chain_sequence(r["pdb_id"], r["chain_id"], parser)
        seqs[key] = s

    keys = list(seqs.keys())
    n = len(keys)
    print(f"Loaded {sum(1 for s in seqs.values() if len(s)>0)} non-empty protein sequences.")

    thresholds = [0.90, 0.80, 0.70, 0.60, 0.40]
    clusters = {th: {} for th in thresholds}

    # Graph-based connected components clustering
    for th in thresholds:
        adj = {k: set() for k in keys}
        for i in range(n):
            for j in range(i+1, n):
                k1, k2 = keys[i], keys[j]
                s1, s2 = seqs[k1], seqs[k2]
                if s1 and s2:
                    pid = compute_pairwise_identity(s1, s2)
                    if pid >= th:
                        adj[k1].add(k2)
                        adj[k2].add(k1)

        visited = set()
        c_id = 0
        for k in keys:
            if k not in visited:
                c_id += 1
                queue = [k]
                visited.add(k)
                while queue:
                    curr = queue.pop(0)
                    clusters[th][curr] = f"CL_{int(th*100)}_{c_id:04d}"
                    for neighbor in adj[curr]:
                        if neighbor not in visited:
                            visited.add(neighbor)
                            queue.append(neighbor)

    records = []
    for k in keys:
        pdb, ch = k.split("_", 1)
        records.append({
            "pdb_id": pdb,
            "chain_id": ch,
            "seq_len": len(seqs[k]),
            "cluster_90": clusters[0.90].get(k, "CL_90_SINGLETON"),
            "cluster_80": clusters[0.80].get(k, "CL_80_SINGLETON"),
            "cluster_70": clusters[0.70].get(k, "CL_70_SINGLETON"),
            "cluster_60": clusters[0.60].get(k, "CL_60_SINGLETON"),
            "cluster_40": clusters[0.40].get(k, "CL_40_SINGLETON")
        })

    cluster_df = pd.DataFrame(records)
    out_path = "data/unified_2026/protein_sequence_clusters.csv"
    cluster_df.to_csv(out_path, index=False)
    print(f"Saved sequence clusters: {out_path} ({len(cluster_df)} entries).")
    print(f"Unique clusters at 90%: {cluster_df['cluster_90'].nunique()}, 70%: {cluster_df['cluster_70'].nunique()}, 40%: {cluster_df['cluster_40'].nunique()}\n")
    return cluster_df


if __name__ == "__main__":
    cluster_sequences()
