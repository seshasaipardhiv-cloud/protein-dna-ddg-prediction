"""
Stage 4 - Step 0: Structure Mapper
===================================
Maps all mutations (850 training + 976 benchmark) to wild-type and mutant PDB structures.
For training mutations without pre-built relaxed mutants, reconstructs the mutant sidechain
using SidechainModeler (ideal geometry + rotamer clash relaxation) and saves the mutant PDB.

Outputs:
  data/unified_2026/stage4/manifests/structure_map.parquet
  data/unified_2026/stage4/manifests/structure_map.csv
"""

import os
import sys
import glob
import copy
import pandas as pd
import numpy as np
from Bio.PDB import PDBParser, PDBIO, Atom

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.preprocessing.sidechain_modeler import SidechainModeler, AA_1_TO_3, VDW_RADII

def reconstruct_mutant_pdb(raw_pdb_path, chain_id, resnum, mut_aa, wt_aa, out_mut_path, modeler=None):
    """Replaces sidechain at (chain_id, resnum) with mut_aa and saves as a valid PDB."""
    if modeler is None:
        modeler = SidechainModeler()
    
    struct = modeler.parser.get_structure('target', raw_pdb_path)
    ca_coord, target_res, surrounding_atoms = modeler.extract_complex_atoms(
        struct, chain_id, resnum, radius=18.0
    )
    # If not found in specified chain, check other chains where residue matches wt_aa
    actual_chain = chain_id
    if (ca_coord is None or target_res is None) and wt_aa:
        wt_3 = AA_1_TO_3.get(wt_aa.upper())
        for model in struct:
            for c in model:
                if resnum in c and c[resnum].resname == wt_3 and 'CA' in c[resnum]:
                    actual_chain = c.id
                    ca_coord, target_res, surrounding_atoms = modeler.extract_complex_atoms(
                        struct, actual_chain, resnum, radius=18.0
                    )
                    break
            if ca_coord is not None:
                break

    if ca_coord is None or target_res is None:
        return False, "Target residue or CA not found", actual_chain

    
    mutant_atoms, status = modeler.model_mutant(target_res, mut_aa, surrounding_atoms, ca_coord)
    if mutant_atoms is None:
        return False, status, actual_chain
    
    # In target_res, keep backbone (N, CA, C, O) and replace sidechain atoms
    # Remove existing sidechain atoms from target_res
    mut_atom_names = {a['name']: a for a in mutant_atoms}
    atoms_to_remove = [a.get_name() for a in target_res.get_atoms() if a.get_name() not in ['N', 'CA', 'C', 'O']]
    for aname in atoms_to_remove:
        target_res.detach_child(aname)
    
    # Update residue name
    mut_3 = AA_1_TO_3.get(mut_aa.upper(), 'ALA')
    target_res.resname = mut_3
    
    # Add new sidechain atoms
    serial = 9000
    for matom in mutant_atoms:
        aname = matom['name']
        if aname in ['N', 'CA', 'C', 'O']:
            continue
        atom_elem = matom['element']
        coord = matom['coord']
        new_atom = Atom.Atom(
            aname, coord, 20.0, 1.0, ' ', aname, serial, atom_elem
        )
        target_res.add(new_atom)
        serial += 1
    
    os.makedirs(os.path.dirname(out_mut_path), exist_ok=True)
    io = PDBIO()
    io.set_structure(struct)
    io.save(out_mut_path)
    return True, "SUCCESS", actual_chain

def main():
    print("=" * 80)
    print("STAGE 4 - STEP 0: STRUCTURE MAPPER")
    print("=" * 80)

    train_path = "results/stage3/train_manifest.parquet"
    bench_path = "results/stage3/benchmark_manifest.parquet"
    mapping_v2_path = "data/processed/mutation_structure_mapping_v2.csv"
    
    out_dir = "data/unified_2026/stage4/manifests"
    mut_pdb_dir = "data/unified_2026/stage4/mutant_pdbs"
    wt_pdb_dir = "data/unified_2026/stage4/wt_pdbs"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(mut_pdb_dir, exist_ok=True)
    os.makedirs(wt_pdb_dir, exist_ok=True)

    df_train = pd.read_parquet(train_path)
    df_bench = pd.read_parquet(bench_path)
    df_map_v2 = pd.read_csv(mapping_v2_path)

    print(f"Loaded {len(df_train)} training mutations, {len(df_bench)} benchmark mutations.")

    records = []
    modeler = SidechainModeler()

    # -------------------------------------------------------------
    # 1. Map Benchmark Mutations (976)
    # -------------------------------------------------------------
    print("\nMapping Benchmark Mutations (N=976)...")
    bench_matched = 0
    for idx, row in df_bench.iterrows():
        eid = df_map_v2.iloc[idx]['Entry_ID']
        wt_path = os.path.abspath(f"data/processed/structures/wt/{eid}_wt.pdb")
        mut_path = os.path.abspath(f"data/processed/structures/relaxed_mutant/{eid}_relaxed_mut.pdb")
        
        wt_exists = os.path.exists(wt_path)
        mut_exists = os.path.exists(mut_path)
        if wt_exists and mut_exists:
            bench_matched += 1
            src = "benchmark_prebuilt"
            quality = "HIGH"
        else:
            src = "missing"
            quality = "NONE"
            
        records.append({
            'mutation_id': row.get('mutation_id', f"BENCH_{idx}"),
            'canonical_mutation_key': row.get('canonical_mutation_key', eid),
            'dataset_split': 'benchmark',
            'pdb_id': str(row.get('pdb_id', '')).upper(),
            'chain_id': str(row.get('chain_id', '')),
            'resnum': int(row.get('pos', 0)),
            'wt_aa': str(row.get('wt_entity', '')),
            'mut_aa': str(row.get('mut_entity', '')),
            'ddg': float(row.get('normalized_ddg_median', np.nan)),
            'wt_pdb_path': wt_path if wt_exists else None,
            'mut_pdb_path': mut_path if mut_exists else None,
            'structure_source': src,
            'structure_quality': quality,
            'reconstructed': False
        })
    print(f"Benchmark structures verified: {bench_matched}/{len(df_bench)}")

    # -------------------------------------------------------------
    # 2. Map Training Mutations (850)
    # -------------------------------------------------------------
    print("\nMapping Training Mutations (N=850)...")
    train_prebuilt = 0
    train_reconstructed = 0
    train_missing = 0

    for idx, row in df_train.iterrows():
        mid = row['mutation_id']
        pdb = str(row['pdb_id']).upper()
        chain = str(row['chain_id'])
        pos = int(row['pos'])
        wt = str(row['wt_entity'])
        mut = str(row['mut_entity'])
        ddg = float(row.get('normalized_ddg_median', np.nan))

        # Check prebuilt expanded
        exp_wt = os.path.abspath(f"data/processed/structures_expanded/wt/{pdb}_{chain}_{pos}_{wt}_{mut}_wt.pdb")
        exp_mut = os.path.abspath(f"data/processed/structures_expanded/relaxed_mutant/{pdb}_{chain}_{pos}_{wt}_{mut}_relaxed_mut.pdb")

        if os.path.exists(exp_wt) and os.path.exists(exp_mut):
            train_prebuilt += 1
            records.append({
                'mutation_id': mid,
                'canonical_mutation_key': row.get('canonical_mutation_key', mid),
                'dataset_split': 'train',
                'pdb_id': pdb,
                'chain_id': chain,
                'resnum': pos,
                'wt_aa': wt,
                'mut_aa': mut,
                'ddg': ddg,
                'wt_pdb_path': exp_wt,
                'mut_pdb_path': exp_mut,
                'structure_source': 'expanded_prebuilt',
                'structure_quality': 'HIGH',
                'reconstructed': False
            })
        else:
            # Check raw PDB
            raw1 = f"data/raw/pdb/{pdb.lower()}.pdb"
            raw2 = f"data/raw/expanded_pdbs/{pdb.lower()}.pdb"
            raw_path = raw1 if os.path.exists(raw1) else (raw2 if os.path.exists(raw2) else None)

            if raw_path is not None:
                # Reconstruct mutant
                reconstructed_mut_path = os.path.abspath(os.path.join(mut_pdb_dir, f"{mid}_mut.pdb"))
                if not os.path.exists(reconstructed_mut_path):
                    ok, msg, actual_chain = reconstruct_mutant_pdb(
                        raw_path, chain, pos, mut, wt, reconstructed_mut_path, modeler=modeler
                    )
                else:
                    ok = True
                    actual_chain = chain

                if ok and os.path.exists(reconstructed_mut_path):
                    train_reconstructed += 1
                    records.append({
                        'mutation_id': mid,
                        'canonical_mutation_key': row.get('canonical_mutation_key', mid),
                        'dataset_split': 'train',
                        'pdb_id': pdb,
                        'chain_id': actual_chain,
                        'resnum': pos,
                        'wt_aa': wt,
                        'mut_aa': mut,
                        'ddg': ddg,
                        'wt_pdb_path': os.path.abspath(raw_path),
                        'mut_pdb_path': reconstructed_mut_path,
                        'structure_source': 'raw_pdb_reconstructed',
                        'structure_quality': 'MEDIUM',
                        'reconstructed': True
                    })
                else:
                    train_missing += 1
                    records.append({
                        'mutation_id': mid,
                        'canonical_mutation_key': row.get('canonical_mutation_key', mid),
                        'dataset_split': 'train',
                        'pdb_id': pdb,
                        'chain_id': chain,
                        'resnum': pos,
                        'wt_aa': wt,
                        'mut_aa': mut,
                        'ddg': ddg,
                        'wt_pdb_path': os.path.abspath(raw_path),
                        'mut_pdb_path': None,
                        'structure_source': 'raw_pdb_reconstruction_failed',
                        'structure_quality': 'LOW',
                        'reconstructed': False
                    })
            else:
                train_missing += 1
                records.append({
                    'mutation_id': mid,
                    'canonical_mutation_key': row.get('canonical_mutation_key', mid),
                    'dataset_split': 'train',
                    'pdb_id': pdb,
                    'chain_id': chain,
                    'resnum': pos,
                    'wt_aa': wt,
                    'mut_aa': mut,
                    'ddg': ddg,
                    'wt_pdb_path': None,
                    'mut_pdb_path': None,
                    'structure_source': 'missing',
                    'structure_quality': 'NONE',
                    'reconstructed': False
                })

    print(f"Training structures mapped: {train_prebuilt} prebuilt, {train_reconstructed} reconstructed, {train_missing} missing/failed")

    # -------------------------------------------------------------
    # 3. Save Manifests
    # -------------------------------------------------------------
    df_all = pd.DataFrame(records)
    out_parquet = os.path.join(out_dir, "structure_map.parquet")
    out_csv = os.path.join(out_dir, "structure_map.csv")
    df_all.to_parquet(out_parquet, index=False)
    df_all.to_csv(out_csv, index=False)

    print("\n" + "=" * 80)
    print("STRUCTURE MAPPER SUMMARY")
    print("=" * 80)
    print(df_all.groupby(['dataset_split', 'structure_source', 'structure_quality']).size())
    print(f"\nTotal mapped structures saved to:\n  {out_parquet}\n  {out_csv}")
    print(f"Total entries: {len(df_all)}")
    print("=" * 80)

if __name__ == '__main__':
    main()
