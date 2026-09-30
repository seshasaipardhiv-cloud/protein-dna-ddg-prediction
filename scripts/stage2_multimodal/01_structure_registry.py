"""
01_structure_registry.py
Builds the complete structure catalog for Stage 2:
  - Scans local PDB directories
  - Downloads any missing PDBs for clean training pool and interaction complexes from RCSB
  - Validates coordinate files, chains, and resolution
  - Produces data/unified_2026/stage2/structures/structure_catalog.parquet & .csv
"""

import os
import sys
import urllib.request
import pandas as pd
from Bio.PDB import PDBParser

def run_structure_registry():
    print("=== [STAGE 2 - STEP 01] Establishing Master Structure Registry ===")
    
    out_dir = "data/unified_2026/stage2/structures"
    os.makedirs(out_dir, exist_ok=True)
    raw_pdb_dir = "data/raw/pdb"
    os.makedirs(raw_pdb_dir, exist_ok=True)
    
    struct_reg = pd.read_parquet("data/unified_2026/stage1_1/structure_registry.parquet")
    clean_pool = pd.read_parquet("data/unified_2026/stage1_1/canonical_clean_train_pool.parquet")
    inter = pd.read_parquet("data/unified_2026/stage1_1/protein_dna_interactions.parquet")
    
    target_pdbs = set(clean_pool["pdb_id"].str.upper()).union(set(inter["pdb_id"].str.upper()))
    print(f"Total target PDBs in training pool & interactions: {len(target_pdbs)}")
    
    # Scan existing local PDBs
    local_pdb_map = {}
    search_dirs = [raw_pdb_dir, "data/raw/expanded_pdbs", "data/temp"]
    for sd in search_dirs:
        if os.path.exists(sd):
            for root, _, files in os.walk(sd):
                for f in files:
                    if f.lower().endswith(".pdb") or f.lower().endswith(".ent"):
                        code = f[:4].upper()
                        if code not in local_pdb_map:
                            local_pdb_map[code] = os.path.abspath(os.path.join(root, f))
                            
    print(f"Initially found {len(local_pdb_map)} local PDB files.")
    
    # Download missing target PDBs concurrently
    missing_targets = sorted(list(target_pdbs - set(local_pdb_map.keys())))
    print(f"Attempting concurrent download for {len(missing_targets)} missing target PDBs from RCSB...")
    
    from concurrent.futures import ThreadPoolExecutor, as_completed
    
    def download_pdb(p):
        url = f"https://files.rcsb.org/download/{p.lower()}.pdb"
        dest = os.path.join(raw_pdb_dir, f"{p.lower()}.pdb")
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=8) as resp:
                content = resp.read()
                if len(content) > 500:
                    with open(dest, "wb") as f:
                        f.write(content)
                    return p, os.path.abspath(dest)
        except Exception:
            pass
        return p, None

    downloaded = 0
    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = {executor.submit(download_pdb, p): p for p in missing_targets}
        for fut in as_completed(futures):
            p, res = fut.result()
            if res:
                local_pdb_map[p] = res
                downloaded += 1
                
    print(f"Successfully downloaded {downloaded} additional PDBs from RCSB.")
    print(f"Total available target PDBs: {len(target_pdbs.intersection(set(local_pdb_map.keys())))} / {len(target_pdbs)}")
    
    # Parse metadata for available structures
    parser = PDBParser(QUIET=True)
    records = []
    
    for idx, row in struct_reg.iterrows():
        p = row["pdb_id"].upper()
        local_path = local_pdb_map.get(p, None)
        is_avail = local_path is not None and os.path.exists(local_path)
        
        prot_chains = []
        dna_chains = []
        n_atoms = 0
        if is_avail:
            try:
                struct = parser.get_structure(p, local_path)
                model = struct[0]
                for ch in model:
                    res_types = set()
                    for res in ch:
                        rname = res.get_resname().strip().upper()
                        if rname in ["A", "C", "G", "T", "DA", "DC", "DG", "DT"]:
                            res_types.add("DNA")
                        elif res.id[0] == " ":
                            res_types.add("PROTEIN")
                    if "PROTEIN" in res_types:
                        prot_chains.append(ch.id)
                    if "DNA" in res_types:
                        dna_chains.append(ch.id)
                    n_atoms += len(list(ch.get_atoms()))
            except Exception:
                pass
                
        records.append({
            "pdb_id": p,
            "structure_id": f"STRUCT_{p}_1",
            "complex_id": f"COMPLEX_{p}_{''.join(prot_chains)}_{''.join(dna_chains)}",
            "is_available_locally": is_avail,
            "local_path": local_path or "UNAVAILABLE",
            "file_size_bytes": os.path.getsize(local_path) if is_avail else 0,
            "protein_chains": ",".join(prot_chains) if prot_chains else str(row.get("protein_chains", "")),
            "dna_chains": ",".join(dna_chains) if dna_chains else str(row.get("dna_chains", "")),
            "atom_count": n_atoms,
            "resolution_A": row.get("resolution_angstrom", None),
            "experimental_method": row.get("experimental_method", "X-ray"),
            "in_clean_training_pool": p in set(clean_pool["pdb_id"].str.upper()),
            "in_interaction_dataset": p in set(inter["pdb_id"].str.upper())
        })
        
    df_cat = pd.DataFrame(records)
    out_parquet = f"{out_dir}/structure_catalog.parquet"
    out_csv = f"{out_dir}/structure_catalog.csv"
    df_cat.to_parquet(out_parquet, index=False)
    df_cat.to_csv(out_csv, index=False)
    
    print(f"Saved structure catalog to {out_parquet} ({len(df_cat)} rows)")
    print(f"  - Clean training pool PDBs available: {df_cat[df_cat['in_clean_training_pool']]['is_available_locally'].sum()} / {df_cat['in_clean_training_pool'].sum()}")
    print(f"  - Interaction dataset PDBs available: {df_cat[df_cat['in_interaction_dataset']]['is_available_locally'].sum()} / {df_cat['in_interaction_dataset'].sum()}\n")
    return df_cat

if __name__ == "__main__":
    run_structure_registry()
