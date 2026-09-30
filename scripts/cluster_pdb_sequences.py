"""
Phase 2: Sequence-Cluster Grouping for 93 PDB Complexes.
Extracts the mutated protein chain sequence for each unique PDB complex.
Performs complete-linkage / threshold clustering at 40% sequence identity.
Saves cluster mapping to data/processed/pdb_sequence_clusters.csv.
"""

import os
import sys
import csv
from collections import defaultdict
from Bio.PDB import PDBParser
from Bio import pairwise2
from Bio.SeqUtils import seq1

def get_chain_sequence(pdb_file, target_chain):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('struct', pdb_file)
    model = structure[0]
    for chain in model:
        if chain.id == target_chain:
            seq_res = []
            for res in chain:
                if res.id[0] == ' ':  # standard residue
                    resname = res.get_resname().strip()
                    try:
                        seq_res.append(seq1(resname))
                    except Exception:
                        pass
            return "".join(seq_res)
    return ""

def main():
    print("=" * 80)
    print("PHASE 2: PDB SEQUENCE CLUSTERING & HOMOLOGY ISOLATION")
    print("=" * 80)
    
    mapping_csv = "data/processed/mutation_structure_mapping_v2.csv"
    pdb_dir = "data/raw/pdb"
    out_csv = "data/processed/pdb_sequence_clusters.csv"
    
    with open(mapping_csv, 'r', encoding='utf-8') as f:
        records = list(csv.DictReader(f))
        
    # Collect unique PDB + target chain
    pdb_chains = {}
    for r in records:
        pdb = r['PDB'].upper()
        chain = r['PDB_Chain']
        if pdb not in pdb_chains:
            pdb_chains[pdb] = chain
            
    print(f"Extracting protein sequences for {len(pdb_chains)} unique PDB complexes...")
    sequences = {}
    for pdb, chain in pdb_chains.items():
        pdb_file = os.path.join(pdb_dir, f"{pdb.lower()}.pdb")
        seq = get_chain_sequence(pdb_file, chain)
        if seq:
            sequences[pdb] = seq
        else:
            print(f"Warning: Empty sequence for {pdb} chain {chain}")
            
    print(f"Successfully extracted {len(sequences)} sequences.")
    
    # Compute pairwise sequence similarity
    pdb_list = sorted(sequences.keys())
    n = len(pdb_list)
    clusters = []
    assigned = {}
    
    cluster_id = 1
    for i in range(n):
        pdb_i = pdb_list[i]
        if pdb_i in assigned:
            continue
        curr_cluster = [pdb_i]
        assigned[pdb_i] = cluster_id
        seq_i = sequences[pdb_i]
        
        for j in range(i + 1, n):
            pdb_j = pdb_list[j]
            if pdb_j in assigned:
                continue
            seq_j = sequences[pdb_j]
            # Fast global alignment
            alignments = pairwise2.align.globalxx(seq_i, seq_j, one_alignment_only=True)
            if alignments:
                matches = alignments[0][2]
                max_len = max(len(seq_i), len(seq_j))
                sim = matches / max_len
                if sim >= 0.40:  # 40% sequence identity threshold
                    curr_cluster.append(pdb_j)
                    assigned[pdb_j] = cluster_id
                    
        clusters.append((cluster_id, curr_cluster))
        cluster_id += 1
        
    print(f"Grouped {len(sequences)} PDB complexes into {len(clusters)} sequence-homology clusters at 40% identity threshold.")
    multimember = [c for c in clusters if len(c[1]) > 1]
    print(f"Clusters with multiple homologous complexes: {len(multimember)}")
    for cid, members in multimember[:5]:
        print(f"  Cluster {cid}: {members}")
        
    # Save mapping
    out_records = []
    for pdb in sorted(sequences.keys()):
        out_records.append({
            'PDB': pdb,
            'Chain': pdb_chains[pdb],
            'Cluster_ID': assigned[pdb],
            'Sequence_Length': len(sequences[pdb])
        })
        
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['PDB', 'Chain', 'Cluster_ID', 'Sequence_Length'])
        writer.writeheader()
        writer.writerows(out_records)
        
    print(f"Saved: {out_csv}")

if __name__ == '__main__':
    main()
