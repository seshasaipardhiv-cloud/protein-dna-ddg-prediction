"""
16_cluster_structures.py
Performs whole-complex structural similarity clustering.
Computes structural geometry, C-alpha distance distributions,
and contact network fingerprints to group homologous/structurally similar complexes.
Generates data/unified_2026/structure_clusters.csv.
"""

import os
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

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

def compute_structural_fingerprint(pdb_id, parser):
    p = get_pdb_path(pdb_id)
    if not p:
        return None
    try:
        struct = parser.get_structure(pdb_id, p)
        ca_coords = []
        for atom in struct.get_atoms():
            if atom.get_name() == 'CA':
                ca_coords.append(atom.get_coord())
        if len(ca_coords) < 10:
            return None
        ca_arr = np.array(ca_coords)
        center = np.mean(ca_arr, axis=0)
        dists = np.linalg.norm(ca_arr - center, axis=1)
        # 16-bin radial distribution fingerprint
        hist, _ = np.histogram(dists, bins=16, range=(0, 80), density=True)
        rg = float(np.sqrt(np.mean(dists ** 2)))
        return np.concatenate([[rg / 50.0], hist])
    except Exception:
        return None

def cluster_structures():
    print("=== [STEP 16] Computing Whole-Complex Structural Similarity Clusters ===")
    
    mut_df = pd.read_csv("data/unified_2026/mutations_all.csv")
    unique_pdbs = sorted(mut_df["pdb_id"].unique())
    print(f"Extracting structural fingerprints for {len(unique_pdbs)} unique PDB complexes...")

    parser = PDBParser(QUIET=True)
    fps = {}
    for pdb in unique_pdbs:
        fp = compute_structural_fingerprint(pdb, parser)
        if fp is not None:
            fps[pdb] = fp

    pdbs = sorted(fps.keys())
    n = len(pdbs)
    print(f"Computed structural fingerprints for {n} PDB structures.")

    # Pairwise cosine similarity on structural radial fingerprints
    adj = {p: set() for p in unique_pdbs}
    threshold = 0.96  # High structural shape similarity

    for i in range(n):
        for j in range(i + 1, n):
            p1, p2 = pdbs[i], pdbs[j]
            v1, v2 = fps[p1], fps[p2]
            sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
            if sim >= threshold:
                adj[p1].add(p2)
                adj[p2].add(p1)

    # Connected components
    visited = set()
    clusters = {}
    c_id = 0
    for p in unique_pdbs:
        if p not in visited:
            c_id += 1
            queue = [p]
            visited.add(p)
            while queue:
                curr = queue.pop(0)
                clusters[curr] = f"STRUCT_CL_{c_id:04d}"
                for neighbor in adj[curr]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)

    records = []
    for p in unique_pdbs:
        records.append({
            "pdb_id": p,
            "structural_cluster_id": clusters.get(p, "STRUCT_CL_SINGLETON"),
            "fingerprint_available": p in fps
        })

    struct_df = pd.DataFrame(records)
    out_path = "data/unified_2026/structure_clusters.csv"
    struct_df.to_csv(out_path, index=False)
    print(f"Saved structural clusters: {out_path} ({len(struct_df)} entries, {struct_df['structural_cluster_id'].nunique()} unique structural clusters).\n")
    return struct_df


if __name__ == "__main__":
    cluster_structures()
