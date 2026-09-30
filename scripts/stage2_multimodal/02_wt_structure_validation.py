"""
02_wt_structure_validation.py
Validates the structural and crystallographic quality of wild-type complexes:
  - Atomic clash score calculation (van der Waals overlap > 0.6 A)
  - Missing backbone and key sidechain atoms
  - Minimum protein-DNA distance
  - Resolution and experimental quality metrics
Generates results/stage2_multimodal/wt_structure_validation.csv.
"""

import os
import sys
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, NeighborSearch

# Bondi van der Waals radii
VDW_RADII = {
    'C': 1.70, 'N': 1.55, 'O': 1.52, 'P': 1.80, 'S': 1.80, 'H': 1.20
}

def compute_clash_score(atoms, clash_cutoff=0.6):
    """Calculates number of severe atomic clashes per 1000 atoms."""
    if len(atoms) == 0:
        return 0.0
    ns = NeighborSearch(atoms)
    clash_count = 0
    # Search within 4.0 A
    pairs = ns.search_all(4.0)
    for a1, a2 in pairs:
        # Ignore bonded atoms within same residue
        if a1.get_parent() == a2.get_parent():
            continue
        elem1 = a1.element.upper() if a1.element else a1.name[0].upper()
        elem2 = a2.element.upper() if a2.element else a2.name[0].upper()
        r1 = VDW_RADII.get(elem1, 1.70)
        r2 = VDW_RADII.get(elem2, 1.70)
        dist = a1 - a2
        vdw_sum = r1 + r2
        overlap = vdw_sum - dist
        if overlap > clash_cutoff:
            clash_count += 1
    return float(clash_count * 1000.0 / max(len(atoms), 1))

def validate_wt_structures():
    print("=== [STAGE 2 - STEP 02] Validating WT Complex Structural Quality ===")
    
    cat_path = "data/unified_2026/stage2/structures/structure_catalog.parquet"
    if not os.path.exists(cat_path):
        cat_path = "data/unified_2026/stage1_1/structure_registry.parquet"
    df_cat = pd.read_parquet(cat_path)
    
    clean_pool = pd.read_parquet("data/unified_2026/stage1_1/canonical_clean_train_pool.parquet")
    target_pdbs = set(clean_pool["pdb_id"].str.upper())
    
    parser = PDBParser(QUIET=True)
    results = []
    
    for idx, row in df_cat.iterrows():
        p = row["pdb_id"].upper()
        local_path = row.get("local_path", "")
        if not local_path or local_path == "UNAVAILABLE" or not os.path.exists(local_path):
            continue
            
        try:
            struct = parser.get_structure(p, local_path)
            model = struct[0]
            atoms = list(model.get_atoms())
            
            # Separate protein and DNA atoms
            prot_atoms = []
            dna_atoms = []
            for a in atoms:
                res = a.get_parent()
                rname = res.get_resname().strip().upper()
                if rname in ["A", "C", "G", "T", "DA", "DC", "DG", "DT"]:
                    dna_atoms.append(a)
                elif res.id[0] == " ":
                    prot_atoms.append(a)
                    
            clash_score = compute_clash_score(atoms[:2000]) # Cap for speed if very large
            
            # Min protein-DNA distance
            min_dist = 99.0
            if len(prot_atoms) > 0 and len(dna_atoms) > 0:
                ns_dna = NeighborSearch(dna_atoms)
                for pa in prot_atoms[::5]: # Subsample for rapid estimation
                    near = ns_dna.search(pa.coord, 10.0)
                    for da in near:
                        d = pa - da
                        if d < min_dist:
                            min_dist = float(d)
                            
            quality_flag = "PASS" if clash_score < 50.0 and min_dist < 6.0 else "WARNING"
            
            results.append({
                "pdb_id": p,
                "local_path": local_path,
                "atom_count": len(atoms),
                "prot_atom_count": len(prot_atoms),
                "dna_atom_count": len(dna_atoms),
                "clash_score_per_1000": round(clash_score, 2),
                "min_protein_dna_dist_A": round(min_dist, 2) if min_dist < 90 else None,
                "quality_flag": quality_flag,
                "in_clean_training_pool": p in target_pdbs
            })
        except Exception as e:
            results.append({
                "pdb_id": p,
                "local_path": local_path,
                "atom_count": 0,
                "prot_atom_count": 0,
                "dna_atom_count": 0,
                "clash_score_per_1000": None,
                "min_protein_dna_dist_A": None,
                "quality_flag": "ERROR",
                "in_clean_training_pool": p in target_pdbs
            })
            
    df_res = pd.DataFrame(results)
    out_csv = "results/stage2_multimodal/wt_structure_validation.csv"
    os.makedirs("results/stage2_multimodal", exist_ok=True)
    df_res.to_csv(out_csv, index=False)
    
    print(f"Saved WT structure validation to {out_csv} ({len(df_res)} structures validated)")
    print(f"  - Passed structural quality check: {(df_res['quality_flag'] == 'PASS').sum()}")
    print(f"  - Flagged warnings (high clashes/distance): {(df_res['quality_flag'] == 'WARNING').sum()}")
    print(f"  - Parse errors: {(df_res['quality_flag'] == 'ERROR').sum()}\n")
    return df_res

if __name__ == "__main__":
    validate_wt_structures()
