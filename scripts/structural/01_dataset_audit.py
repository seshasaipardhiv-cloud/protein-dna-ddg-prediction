"""
01_dataset_audit.py
Audit all mutation datasets and structural files in the repository.
Answers:
1. What WT structures exist?
2. What MUT structures exist?
3. Which WT/MUT structures can be paired?
4. How many valid structural mutation examples exist?
Outputs:
- data/structural/01_dataset_audit_mutations.parquet (and .csv)
- reports/structural/01_dataset_audit.txt
- reports/structural/01_dataset_audit.json
"""

import os
import sys
import glob
import json
from pathlib import Path
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

# Standard 20 amino acids
AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
       'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}
DNA3 = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

def main():
    print("=" * 70)
    print("STEP 01: DATASET & STRUCTURE AUDIT")
    print("=" * 70)

    reports = []
    def log(msg=""):
        print(msg)
        reports.append(msg)

    # 1. Audit Available PDB Files
    log("\n[1] PDB FILE REPOSITORY INVENTORY")
    raw_pdb_files = {}
    for d in ["data/raw/pdb", "data/raw/expanded_pdbs"]:
        if os.path.exists(d):
            count = 0
            for f in glob.glob(os.path.join(d, "*.pdb")):
                pdb_id = os.path.splitext(os.path.basename(f))[0].upper()
                if pdb_id not in raw_pdb_files:
                    raw_pdb_files[pdb_id] = os.path.abspath(f)
                count += 1
            log(f"  {d:<30}: {count} PDB files")
    log(f"  Total unique raw WT PDB complexes: {len(raw_pdb_files)}")

    # Mutant structure directories
    mut_dirs = {
        "processed_structures_relaxed": "data/processed/structures/relaxed_mutant",
        "processed_structures_raw": "data/processed/structures/raw_mutant",
        "processed_expanded_relaxed": "data/processed/structures_expanded/relaxed_mutant",
        "processed_expanded_raw": "data/processed/structures_expanded/raw_mutant",
        "pempni_mt": "data/temp/PEMPNI/MT_PDB",
        "stage4_mutant_pdbs": "data/unified_2026/stage4/mutant_pdbs"
    }

    mut_inventories = {}
    for name, p in mut_dirs.items():
        if os.path.exists(p):
            flist = glob.glob(os.path.join(p, "*.pdb"))
            mut_inventories[name] = {os.path.basename(f): os.path.abspath(f) for f in flist}
            log(f"  {name:<30}: {len(flist)} files ({p})")
        else:
            mut_inventories[name] = {}
            log(f"  {name:<30}: [DIR NOT FOUND] ({p})")

    # 2. Audit Existing Mutation Datasets
    log("\n[2] MUTATION DATASETS AUDIT")
    datasets_to_check = {
        "stage111_dedup_pool": "artifacts/stage111/STAGE111_REPAIRED_DEDUPLICATED_POOL.parquet",
        "stage2_registry": "data/unified_2026/stage2/structures/mutant_modeling_registry.parquet",
        "canonical_clean_train_pool": "data/unified_2026/canonical_clean_train_pool.parquet",
        "pronab_derived_raw": "data/raw/pronab_derived_mmcsm_na_single_mutations_raw.csv"
    }

    dfs = {}
    for name, path in datasets_to_check.items():
        if os.path.exists(path):
            if path.endswith(".parquet"):
                df = pd.read_parquet(path)
            else:
                df = pd.read_csv(path)
            dfs[name] = df
            log(f"  Dataset: {name:<26} | Rows: {len(df):<6} | Cols: {len(df.columns)}")
        else:
            log(f"  Dataset: {name:<26} | NOT FOUND")

    # Focus on the most comprehensive datasets: stage2_registry (2,276 mutations) and stage111_pool (1,397 mutations)
    log("\n[3] STRUCTURAL MAPPING & AUDIT")

    # Let's inspect stage2_registry as it covers protein and DNA mutations
    if "stage2_registry" in dfs:
        reg = dfs["stage2_registry"]
        log(f"  Analyzing stage2 mutant modeling registry ({len(reg)} mutations)...")
        log(f"  Columns: {list(reg.columns)}")
        
        type_counts = reg["mutation_type"].value_counts().to_dict()
        log(f"  Mutation Types: {type_counts}")

        # Check WT PDB presence
        reg["has_wt_pdb"] = reg["pdb_id"].str.upper().apply(lambda x: x in raw_pdb_files)
        log(f"  WT PDB present in repository: {reg['has_wt_pdb'].sum()} / {len(reg)} ({reg['has_wt_pdb'].mean()*100:.1f}%)")

        # Check modeled mutant presence
        # Let's check how mutant files are named
        # For expanded: {PDB}_{chain}_{pos}_{wt}_{mut}_relaxed_mut.pdb
        # For benchmark: mmCSM_DNA_{idx:04d}_relaxed_mut.pdb
        expanded_muts = mut_inventories.get("processed_expanded_relaxed", {})
        bench_muts = mut_inventories.get("processed_structures_relaxed", {})
        stage4_muts = mut_inventories.get("stage4_mutant_pdbs", {})

        def find_mut_file(row):
            pdb = str(row.get("pdb_id", "")).upper()
            chain = str(row.get("chain_id", ""))
            pos = str(row.get("pos", ""))
            wt = str(row.get("wt_entity", ""))
            mut = str(row.get("mut_entity", ""))
            mid = str(row.get("mutation_id", ""))

            # Try candidate filenames
            # 1. Expanded format: 10MH_A_106_R_A_relaxed_mut.pdb
            cand1 = f"{pdb}_{chain}_{pos}_{wt}_{mut}_relaxed_mut.pdb"
            if cand1 in expanded_muts:
                return expanded_muts[cand1], "expanded_relaxed_rotamer_lbfgs"
            
            # 2. Stage4 format: MUT_P_1B69_A_A57C_mut.pdb
            cand2 = f"MUT_P_{pdb}_{chain}_{wt}{pos}{mut}_mut.pdb"
            if cand2 in stage4_muts:
                return stage4_muts[cand2], "stage4_modeled"
            
            # 3. Check local_pdb_path from registry
            local_p = str(row.get("local_pdb_path", ""))
            if local_p and os.path.exists(local_p):
                return local_p, "registry_local_pdb"

            # 4. Try matching in bench_muts if row has index or mapping
            return None, None

        mut_paths = []
        mut_sources = []
        for _, row in reg.iterrows():
            p, s = find_mut_file(row)
            mut_paths.append(p)
            mut_sources.append(s)

        reg["mut_structure_path"] = mut_paths
        reg["mut_structure_source"] = mut_sources
        reg["has_mut_structure"] = [p is not None for p in mut_paths]

        log(f"  MUT structure found: {reg['has_mut_structure'].sum()} / {len(reg)} ({reg['has_mut_structure'].mean()*100:.1f}%)")
        source_counts = pd.Series(mut_sources).value_counts(dropna=False).to_dict()
        log(f"  MUT structure sources: {source_counts}")

    # Now let's audit stage111 repaired deduplicated pool (1,397 mutations)
    if "stage111_dedup_pool" in dfs:
        p111 = dfs["stage111_dedup_pool"]
        log(f"\n  Analyzing stage111 deduplicated pool ({len(p111)} mutations)...")
        # mut_key format: 10MH_A_106_R_A
        p111["pdb_id"] = p111["mut_key"].apply(lambda k: k.split("_")[0].upper())
        p111["has_wt_pdb"] = p111["pdb_id"].apply(lambda p: p in raw_pdb_files)
        log(f"  WT PDB coverage: {p111['has_wt_pdb'].sum()} / {len(p111)} ({p111['has_wt_pdb'].mean()*100:.1f}%)")

        expanded_muts = mut_inventories.get("processed_expanded_relaxed", {})
        def find_p111_mut(row):
            mkey = str(row["mut_key"]).upper()
            cand1 = f"{mkey}_relaxed_mut.pdb"
            if cand1 in expanded_muts:
                return expanded_muts[cand1], "expanded_relaxed_rotamer_lbfgs"
            # Try raw mutant
            raw_expanded = mut_inventories.get("processed_expanded_raw", {})
            cand2 = f"{mkey}_raw_mut.pdb"
            if cand2 in raw_expanded:
                return raw_expanded[cand2], "expanded_raw_rotamer"
            return None, None

        mut_paths = []
        mut_sources = []
        for _, row in p111.iterrows():
            p, s = find_p111_mut(row)
            mut_paths.append(p)
            mut_sources.append(s)

        p111["mut_structure_path"] = mut_paths
        p111["mut_structure_source"] = mut_sources
        p111["has_mut_structure"] = [p is not None for p in mut_paths]

        log(f"  MUT structure coverage: {p111['has_mut_structure'].sum()} / {len(p111)} ({p111['has_mut_structure'].mean()*100:.1f}%)")

    # 4. Save combined audit table
    out_dir = Path("data/structural")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_table = out_dir / "01_dataset_audit_mutations.parquet"
    if "stage2_registry" in dfs:
        dfs["stage2_registry"].to_parquet(out_table, index=False)
        dfs["stage2_registry"].to_csv(out_dir / "01_dataset_audit_mutations.csv", index=False)
        log(f"\n[SAVED] Saved audit table to {out_table} and .csv")

    rep_dir = Path("reports/structural")
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_txt = rep_dir / "01_dataset_audit.txt"
    rep_txt.write_text("\n".join(reports), encoding="utf-8")
    log(f"[SAVED] Saved audit report to {rep_txt}")

if __name__ == "__main__":
    main()
