"""
Script to batch-generate and cache 3D voxel representations for all 976 mutations.
Parses wild-type PDBs, constructs mutant structures with steric clash relaxation,
and saves compressed .npz files containing v_wt, v_mut, and v_diff tensors.
"""

import os
import sys
import time
import csv
import numpy as np
from Bio.PDB import PDBParser

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing.sidechain_modeler import SidechainModeler
from src.preprocessing.voxelizer import Voxelizer, save_voxel_cache

def main():
    mapping_csv = "data/processed/mutation_structure_mapping_v2.csv"
    pdb_dir = "data/raw/pdb"
    cache_dir = "data/processed/voxels"
    os.makedirs(cache_dir, exist_ok=True)

    with open(mapping_csv, "r", encoding="utf-8") as f:
        records = list(csv.DictReader(f))

    print(f"Total mutation records to process: {len(records)}")

    modeler = SidechainModeler()
    voxelizer = Voxelizer(box_size=20.0, voxel_size=1.0)

    structures = {}
    success_count = 0
    fail_count = 0
    failures = []

    start_time = time.time()

    for idx, r in enumerate(records):
        eid = r['Entry_ID']
        pdb_id = r['PDB'].lower()
        chain_id = r['PDB_Chain']
        res_num = int(r['PDB_Residue_Number'])
        dataset_wt = r['Dataset_WT']
        dataset_mut = r['Dataset_Mutant']

        out_file = os.path.join(cache_dir, f"{eid}.npz")
        if os.path.exists(out_file):
            success_count += 1
            if (idx + 1) % 100 == 0:
                print(f"[{idx+1}/{len(records)}] Already cached: {eid}")
            continue

        pdb_file = os.path.join(pdb_dir, f"{pdb_id}.pdb")
        if not os.path.exists(pdb_file):
            fail_count += 1
            failures.append((eid, pdb_id, "Missing PDB file"))
            continue

        if pdb_id not in structures:
            structures[pdb_id] = modeler.parser.get_structure(pdb_id, pdb_file)
        struct = structures[pdb_id]

        ca_coord, target_res, surrounding_atoms = modeler.extract_complex_atoms(
            struct, chain_id, res_num, radius=18.0
        )

        if ca_coord is None or target_res is None:
            fail_count += 1
            failures.append((eid, pdb_id, "Target residue or CA missing in structure"))
            continue

        mut_atoms, status = modeler.model_mutant(
            target_res, dataset_mut, surrounding_atoms, ca_coord
        )

        if status != "SUCCESS" or mut_atoms is None:
            fail_count += 1
            failures.append((eid, pdb_id, f"Mutant modeling failed: {status}"))
            continue

        # Combine surrounding atoms with mutant residue atoms
        # Exclude original target residue atoms from surrounding
        target_seq = target_res.id[1]
        other_atoms = [
            a for a in surrounding_atoms
            if not (a['chain'] == chain_id and a['resseq'] == target_seq)
        ]
        
        # Mutant complex atom list
        mutant_complex_atoms = list(other_atoms)
        for ma in mut_atoms:
            mutant_complex_atoms.append({
                'element': ma['element'],
                'coord': ma['coord'],
                'is_dna': False
            })

        # Wild-type complex atom list (all surrounding atoms including WT target residue)
        wt_complex_atoms = surrounding_atoms

        # Generate representations
        v_wt, v_mut, v_diff = voxelizer.build_sample_representations(
            wt_complex_atoms, mutant_complex_atoms, ca_coord
        )

        save_voxel_cache(cache_dir, eid, v_wt, v_mut, v_diff)
        success_count += 1

        if (idx + 1) % 100 == 0 or (idx + 1) == len(records):
            elapsed = time.time() - start_time
            rate = (idx + 1) / elapsed
            print(f"[{idx+1}/{len(records)}] Processed {eid} | Success: {success_count}, Fail: {fail_count} ({rate:.1f} rec/s)")

    print(f"\nVoxelization complete in {time.time() - start_time:.1f}s.")
    print(f"Total Successful: {success_count} / {len(records)}")
    print(f"Total Failed: {fail_count}")
    if failures:
        print(f"Failure samples: {failures[:10]}")

if __name__ == "__main__":
    main()
