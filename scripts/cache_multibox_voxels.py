"""
Precompute multi-box 3D voxel representations (16 A, 24 A, 30 A) for all 976 mutations.
Enables spatial resolution and box-size ablation experiments.
"""

import os
import sys
import csv
import time
import numpy as np

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing.sidechain_modeler import SidechainModeler
from src.preprocessing.voxelizer import Voxelizer, save_voxel_cache

def main():
    mapping_csv = "data/processed/mutation_structure_mapping_v2.csv"
    pdb_dir = "data/raw/pdb"

    box_sizes = [16.0, 24.0, 30.0]
    cache_dirs = {
        size: f"data/processed/voxels_{int(size)}A"
        for size in box_sizes
    }
    for d in cache_dirs.values():
        os.makedirs(d, exist_ok=True)

    with open(mapping_csv, "r", encoding="utf-8") as f:
        records = list(csv.DictReader(f))

    print(f"Total mutation records to process: {len(records)} for box sizes: {box_sizes}")

    modeler = SidechainModeler()
    voxelizers = {size: Voxelizer(box_size=size, voxel_size=1.0) for size in box_sizes}

    structures = {}
    success_count = 0
    t0 = time.time()

    for idx, r in enumerate(records):
        eid = r['Entry_ID']
        pdb_id = r['PDB'].lower()
        chain_id = r['PDB_Chain']
        res_num = int(r['PDB_Residue_Number'])
        dataset_mut = r['Dataset_Mutant']

        # Check if all sizes are already cached
        all_cached = all(os.path.exists(os.path.join(cache_dirs[s], f"{eid}.npz")) for s in box_sizes)
        if all_cached:
            success_count += 1
            continue

        pdb_file = os.path.join(pdb_dir, f"{pdb_id}.pdb")
        if pdb_id not in structures:
            structures[pdb_id] = modeler.parser.get_structure(pdb_id, pdb_file)
        struct = structures[pdb_id]

        # Extract atoms with larger radius for 30A box
        ca_coord, target_res, surrounding_atoms = modeler.extract_complex_atoms(
            struct, chain_id, res_num, radius=22.0
        )
        if ca_coord is None or target_res is None:
            continue

        mut_atoms, status = modeler.model_mutant(
            target_res, dataset_mut, surrounding_atoms, ca_coord
        )
        if status != "SUCCESS" or mut_atoms is None:
            continue

        target_seq = target_res.id[1]
        other_atoms = [
            a for a in surrounding_atoms
            if not (a['chain'] == chain_id and a['resseq'] == target_seq)
        ]
        mutant_complex_atoms = list(other_atoms)
        for ma in mut_atoms:
            mutant_complex_atoms.append({
                'element': ma['element'],
                'coord': ma['coord'],
                'is_dna': False
            })

        wt_complex_atoms = surrounding_atoms

        # Voxelize each box size
        for size in box_sizes:
            out_f = os.path.join(cache_dirs[size], f"{eid}.npz")
            if not os.path.exists(out_f):
                v_wt, v_mut, v_diff = voxelizers[size].build_sample_representations(
                    wt_complex_atoms, mutant_complex_atoms, ca_coord
                )
                save_voxel_cache(cache_dirs[size], eid, v_wt, v_mut, v_diff)

        success_count += 1
        if (idx + 1) % 100 == 0 or (idx + 1) == len(records):
            rate = (idx + 1) / (time.time() - t0)
            print(f"[{idx+1}/{len(records)}] Multi-box voxels cached | Rate: {rate:.1f} rec/s")

    print(f"Multi-box voxelization completed in {time.time() - t0:.1f}s. Total successful: {success_count}/{len(records)}")

if __name__ == '__main__':
    main()
