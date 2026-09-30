"""
Stage 4 - Step 1: 3D Voxelizer Engine
======================================
Builds mutation-centered 3D volumetric representations (20 physical channels)
for WT and MUT structures, computes WT, MUT, DELTA (MUT-WT), and ABS_DELTA (|MUT-WT|),
and applies deterministic local coordinate frame alignment.

Outputs:
  data/unified_2026/stage4/voxel/{mutation_id}.npz
"""

import os
import sys
import math
import argparse
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

# Bondi radii
VDW_RADII = {
    'C': 1.70, 'N': 1.55, 'O': 1.52, 'P': 1.80, 'S': 1.80, 'H': 1.20
}

CHANNEL_NAMES = [
    'prot_C', 'prot_N', 'prot_O', 'prot_S_P',
    'pos_charge', 'neg_charge', 'hydrophobic', 'polar', 'aromatic',
    'h_donor', 'h_acceptor',
    'dna_A', 'dna_C', 'dna_G', 'dna_T', 'dna_backbone',
    'prot_occupancy', 'dna_occupancy', 'interface_proxy', 'sasa_proxy'
]

DNA_RESIDUES = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

POSITIVE_AA = {'ARG', 'LYS', 'HIS'}
NEGATIVE_AA = {'ASP', 'GLU'}
HYDROPHOBIC_AA = {'ALA', 'VAL', 'LEU', 'ILE', 'MET', 'PHE', 'TRP', 'PRO'}
POLAR_AA = {'SER', 'THR', 'ASN', 'GLN', 'CYS', 'TYR'}
AROMATIC_AA = {'PHE', 'TYR', 'TRP', 'HIS'}

DONOR_ATOMS = {
    ('ARG', 'NE'), ('ARG', 'NH1'), ('ARG', 'NH2'),
    ('LYS', 'NZ'), ('HIS', 'ND1'), ('HIS', 'NE2'),
    ('TRP', 'NE1'), ('ASN', 'ND2'), ('GLN', 'NE2'),
    ('SER', 'OG'), ('THR', 'OG1'), ('TYR', 'OH'), ('CYS', 'SG')
}
ACCEPTOR_ATOMS = {
    ('ASP', 'OD1'), ('ASP', 'OD2'), ('GLU', 'OE1'), ('GLU', 'OE2'),
    ('ASN', 'OD1'), ('GLN', 'OE1'), ('HIS', 'ND1'), ('HIS', 'NE2'),
    ('SER', 'OG'), ('THR', 'OG1'), ('TYR', 'OH'), ('CYS', 'SG')
}

def get_24_cubic_rotations():
    """Generates all 24 proper rotations of the octahedral (cube) group SO(3)."""
    matrices = []
    # Permutations of (x, y, z)
    perms = [
        [0, 1, 2], [1, 2, 0], [2, 0, 1],
        [0, 2, 1], [2, 1, 0], [1, 0, 2]
    ]
    # Signs (+1, -1)
    signs = [
        [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1],
        [-1, -1, -1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]
    ]
    for p in perms:
        for s in signs:
            M = np.zeros((3, 3), dtype=np.float32)
            M[0, p[0]] = s[0]
            M[1, p[1]] = s[1]
            M[2, p[2]] = s[2]
            if np.isclose(np.linalg.det(M), 1.0):
                # Avoid duplicates
                if not any(np.allclose(M, existing) for existing in matrices):
                    matrices.append(M)
    return np.array(matrices)  # (24, 3, 3)

def compute_local_frame(target_res):
    """
    Computes deterministic local coordinate frame from N, CA, C backbone atoms.
    Returns:
      center: np.array (3,)
      R: np.array (3, 3) rotation matrix such that x_local = R @ (x_global - center)
      quality: str
    """
    if target_res is not None and 'CA' in target_res:
        ca = target_res['CA'].get_coord()
        if 'N' in target_res and 'C' in target_res:
            n = target_res['N'].get_coord()
            c = target_res['C'].get_coord()
            
            # v1: CA -> C
            v1 = c - ca
            norm1 = np.linalg.norm(v1)
            if norm1 > 1e-6:
                v1 /= norm1
            else:
                v1 = np.array([1.0, 0.0, 0.0])
                
            # v_temp: CA -> N
            vt = n - ca
            v3 = np.cross(v1, vt)
            norm3 = np.linalg.norm(v3)
            if norm3 > 1e-6:
                v3 /= norm3
            else:
                v3 = np.array([0.0, 0.0, 1.0])
                
            v2 = np.cross(v3, v1)
            R = np.vstack([v1, v2, v3])
            return ca, R, 'HIGH'
        return ca, np.eye(3, dtype=np.float32), 'MEDIUM'
    return np.zeros(3, dtype=np.float32), np.eye(3, dtype=np.float32), 'FALLBACK'

def extract_atoms_and_features(structure, center, radius=16.0):
    """Extracts all atoms within radius Å from center with feature assignments."""
    atoms = []
    prot_coords = []
    dna_coords = []

    for model in structure:
        for chain in model:
            c_id = chain.id
            for res in chain:
                resname = res.resname.strip().upper()
                is_dna = (resname in DNA_RESIDUES or res.id[0].startswith('H_D'))
                res_seq = res.id[1]
                
                for atom in res.get_atoms():
                    elem = atom.element.upper() if atom.element else atom.get_name()[0].upper()
                    if elem == 'H':
                        continue
                    coord = atom.get_coord()
                    d = np.linalg.norm(coord - center)
                    if d <= radius:
                        atoms.append({
                            'element': elem,
                            'name': atom.get_name().strip(),
                            'coord': coord,
                            'is_dna': is_dna,
                            'resname': resname,
                            'chain': c_id,
                            'resseq': res_seq
                        })
                        if is_dna:
                            dna_coords.append(coord)
                        else:
                            prot_coords.append(coord)

    prot_coords = np.array(prot_coords) if prot_coords else None
    dna_coords = np.array(dna_coords) if dna_coords else None

    # Compute interface and neighbor densities
    for atom in atoms:
        c = atom['coord']
        if atom['is_dna']:
            if prot_coords is not None and len(prot_coords) > 0:
                min_d = np.min(np.linalg.norm(prot_coords - c, axis=1))
                atom['is_interface'] = (min_d <= 4.5)
            else:
                atom['is_interface'] = False
        else:
            if dna_coords is not None and len(dna_coords) > 0:
                min_d = np.min(np.linalg.norm(dna_coords - c, axis=1))
                atom['is_interface'] = (min_d <= 4.5)
            else:
                atom['is_interface'] = False

    return atoms

class VoxelizerEngine:
    def __init__(self, box_size=24.0, voxel_size=1.5):
        self.box_size = float(box_size)
        self.voxel_size = float(voxel_size)
        self.G = int(round(self.box_size / self.voxel_size))
        self.num_channels = len(CHANNEL_NAMES)
        
        half = self.box_size / 2.0
        self.coords_1d = np.linspace(-half + self.voxel_size/2.0,
                                     half - self.voxel_size/2.0,
                                     self.G)
        X, Y, Z = np.meshgrid(self.coords_1d, self.coords_1d, self.coords_1d, indexing='ij')
        self.grid_coords = np.stack([X, Y, Z], axis=-1)

    def voxelize(self, atoms, center, R):
        """
        Builds (20, G, G, G) float32 tensor from list of atoms in local frame R @ (coord - center).
        """
        grid = np.zeros((self.num_channels, self.G, self.G, self.G), dtype=np.float32)
        half_box = self.box_size / 2.0

        if not atoms:
            return grid

        # Precompute neighbor counts for SASA proxy
        all_coords = np.array([a['coord'] for a in atoms])
        
        for idx, atom in enumerate(atoms):
            # Transform to local coordinate frame
            rel_coord = R @ (atom['coord'] - center)
            elem = atom['element']
            r_vdw = VDW_RADII.get(elem, 1.70)
            cutoff = r_vdw + 0.5
            
            # Check bounding box
            if np.any(np.abs(rel_coord) > (half_box + cutoff)):
                continue

            sigma = r_vdw * 0.5
            two_sigma_sq = 2.0 * (sigma ** 2)

            min_idx = np.clip(np.floor((rel_coord - cutoff + half_box) / self.voxel_size).astype(int), 0, self.G - 1)
            max_idx = np.clip(np.ceil((rel_coord + cutoff + half_box) / self.voxel_size).astype(int), 0, self.G - 1)

            sub_grid = self.grid_coords[min_idx[0]:max_idx[0]+1,
                                        min_idx[1]:max_idx[1]+1,
                                        min_idx[2]:max_idx[2]+1]

            diffs = sub_grid - rel_coord
            dist_sq = np.sum(diffs ** 2, axis=-1)
            mask = dist_sq <= (cutoff ** 2)
            densities = (np.exp(-dist_sq / two_sigma_sq) * mask).astype(np.float32)

            # Determine active channels for this atom
            active_channels = []
            is_dna = atom['is_dna']
            resname = atom['resname']
            aname = atom['name']

            if not is_dna:
                active_channels.append(16)  # prot_occupancy
                if elem == 'C': active_channels.append(0)
                elif elem == 'N': active_channels.append(1)
                elif elem == 'O': active_channels.append(2)
                elif elem in ['S', 'P']: active_channels.append(3)

                if resname in POSITIVE_AA: active_channels.append(4)
                if resname in NEGATIVE_AA: active_channels.append(5)
                if resname in HYDROPHOBIC_AA: active_channels.append(6)
                if resname in POLAR_AA: active_channels.append(7)
                if resname in AROMATIC_AA: active_channels.append(8)

                if (resname, aname) in DONOR_ATOMS or aname == 'N': active_channels.append(9)
                if (resname, aname) in ACCEPTOR_ATOMS or aname == 'O': active_channels.append(10)
            else:
                active_channels.append(17)  # dna_occupancy
                if resname in ['DA', 'ADE', 'A']: active_channels.append(11)
                elif resname in ['DC', 'CYT', 'C']: active_channels.append(12)
                elif resname in ['DG', 'GUA', 'G']: active_channels.append(13)
                elif resname in ['DT', 'THY', 'T']: active_channels.append(14)
                
                if elem in ['P', 'O1P', 'O2P', 'OP1', 'OP2'] or "'" in aname or aname in ['P', 'O3P']:
                    active_channels.append(15)  # dna_backbone

            if atom.get('is_interface', False):
                active_channels.append(18)  # interface_proxy

            # SASA proxy: inverse local neighbor density
            n_nbrs = np.sum(np.linalg.norm(all_coords - atom['coord'], axis=1) <= 4.0)
            sasa_weight = 1.0 / (1.0 + n_nbrs)

            for ch in active_channels:
                grid[ch,
                     min_idx[0]:max_idx[0]+1,
                     min_idx[1]:max_idx[1]+1,
                     min_idx[2]:max_idx[2]+1] += densities

            # Channel 19: SASA
            grid[19,
                 min_idx[0]:max_idx[0]+1,
                 min_idx[1]:max_idx[1]+1,
                 min_idx[2]:max_idx[2]+1] += (densities * sasa_weight)

        return grid

def process_single_mutation(row, engine, parser, out_dir):
    """Processes WT and MUT structures for a single mutation and saves compressed npz."""
    mid = row['mutation_id']
    out_file = os.path.join(out_dir, f"{mid}.npz")
    if os.path.exists(out_file):
        return True, "already_cached"

    wt_path = row.get('wt_pdb_path')
    mut_path = row.get('mut_pdb_path')

    if not isinstance(wt_path, str) or not os.path.exists(wt_path):
        # Missing structure fallback: save empty volume
        empty = np.zeros((engine.num_channels, engine.G, engine.G, engine.G), dtype=np.float32)
        np.savez_compressed(
            out_file,
            wt=empty, mut=empty, delta=empty, abs_delta=empty,
            meta=np.array([{'status': 'missing_wt', 'mutation_id': mid}], dtype=object)
        )
        return False, "missing_wt"

    try:
        wt_struct = parser.get_structure('wt', wt_path)
    except Exception as e:
        empty = np.zeros((engine.num_channels, engine.G, engine.G, engine.G), dtype=np.float32)
        np.savez_compressed(
            out_file,
            wt=empty, mut=empty, delta=empty, abs_delta=empty,
            meta=np.array([{'status': 'parse_error_wt', 'err': str(e)}], dtype=object)
        )
        return False, f"parse_error_wt: {e}"

    # Find target residue in WT
    chain_id = str(row.get('chain_id', ''))
    resnum = int(row.get('resnum', 0))
    target_res = None
    for model in wt_struct:
        if chain_id in model and resnum in model[chain_id]:
            target_res = model[chain_id][resnum]
            break
        # Fallback search across chains
        for c in model:
            if resnum in c:
                target_res = c[resnum]
                break
        if target_res is not None:
            break

    center, R, frame_qual = compute_local_frame(target_res)
    radius = (engine.box_size / 2.0) * math.sqrt(3.0) + 2.0

    wt_atoms = extract_atoms_and_features(wt_struct, center, radius=radius)
    v_wt = engine.voxelize(wt_atoms, center, R)

    # Mutant structure
    if isinstance(mut_path, str) and os.path.exists(mut_path):
        try:
            mut_struct = parser.get_structure('mut', mut_path)
            mut_atoms = extract_atoms_and_features(mut_struct, center, radius=radius)
            v_mut = engine.voxelize(mut_atoms, center, R)
        except Exception as e:
            v_mut = v_wt.copy()
    else:
        v_mut = v_wt.copy()

    v_delta = v_mut - v_wt
    v_abs_delta = np.abs(v_delta)

    meta = {
        'mutation_id': mid,
        'center_xyz': center.tolist(),
        'rotation_matrix': R.tolist(),
        'frame_quality': frame_qual,
        'box_size': engine.box_size,
        'voxel_size': engine.voxel_size,
        'grid_shape': [engine.G, engine.G, engine.G],
        'channel_names': CHANNEL_NAMES,
        'wt_atoms_in_box': len(wt_atoms)
    }

    np.savez_compressed(
        out_file,
        wt=v_wt.astype(np.float32),
        mut=v_mut.astype(np.float32),
        delta=v_delta.astype(np.float32),
        abs_delta=v_abs_delta.astype(np.float32),
        meta=np.array([meta], dtype=object)
    )
    return True, "SUCCESS"

def main():
    parser_arg = argparse.ArgumentParser()
    parser_arg.add_argument('--box_size', type=float, default=24.0, help="Bounding box edge in Angstroms")
    parser_arg.add_argument('--voxel_size', type=float, default=1.5, help="Voxel edge in Angstroms (24/1.5=16)")
    parser_arg.add_argument('--out_dir', type=str, default="data/unified_2026/stage4/voxel")
    parser_arg.add_argument('--limit', type=int, default=None)
    args = parser_arg.parse_args()

    print("=" * 80)
    print("STAGE 4 - STEP 1: 3D VOXELIZER ENGINE")
    print("=" * 80)
    print(f"Box size: {args.box_size} A, Voxel size: {args.voxel_size} A -> Grid: {int(round(args.box_size/args.voxel_size))}^3")
    print(f"Channels: {len(CHANNEL_NAMES)} physical channels (80 channels total per mutation)")
    print(f"Output directory: {args.out_dir}")

    os.makedirs(args.out_dir, exist_ok=True)
    manifest_path = "data/unified_2026/stage4/manifests/structure_map.parquet"
    if not os.path.exists(manifest_path):
        print(f"Error: {manifest_path} not found. Run 00_structure_mapper.py first.")
        sys.exit(1)

    df_map = pd.read_parquet(manifest_path)
    if args.limit:
        df_map = df_map.head(args.limit)

    engine = VoxelizerEngine(box_size=args.box_size, voxel_size=args.voxel_size)
    parser = PDBParser(QUIET=True)

    success_cnt = 0
    cached_cnt = 0
    fail_cnt = 0

    total = len(df_map)
    for idx, row in df_map.iterrows():
        ok, msg = process_single_mutation(row, engine, parser, args.out_dir)
        if ok:
            if msg == "already_cached":
                cached_cnt += 1
            else:
                success_cnt += 1
        else:
            fail_cnt += 1

        if (idx + 1) % 100 == 0 or (idx + 1) == total:
            print(f"[{idx+1}/{total}] Done: {success_cnt} computed, {cached_cnt} cached, {fail_cnt} fallback/failed")

    print("\n" + "=" * 80)
    print("VOXELIZER SUMMARY")
    print("=" * 80)
    print(f"Total processed: {total}")
    print(f"Successfully computed: {success_cnt}")
    print(f"Already cached: {cached_cnt}")
    print(f"Missing/failed fallbacks: {fail_cnt}")
    print(f"All voxel files saved in: {args.out_dir}")
    print("=" * 80)

if __name__ == '__main__':
    main()
