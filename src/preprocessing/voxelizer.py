"""
3D Voxelization Engine for Protein-DNA Mutation Complexes.
Constructs cubic bounding grids centered at the mutation CA position,
maps atoms to 8 distinct physical channels (Protein C, N, O, S; DNA C, N, O, P),
and computes continuous Gaussian spatial densities.
"""

import os
import math
import numpy as np

# Standard Bondi radii
VDW_RADII = {
    'C': 1.70, 'N': 1.55, 'O': 1.52, 'P': 1.80, 'S': 1.80, 'H': 1.20
}

CHANNEL_NAMES = [
    'Protein_C', 'Protein_N', 'Protein_O', 'Protein_S',
    'DNA_C', 'DNA_N', 'DNA_O', 'DNA_P'
]

CHANNEL_MAP = {
    (False, 'C'): 0, (False, 'N'): 1, (False, 'O'): 2, (False, 'S'): 3,
    (True, 'C'): 4,  (True, 'N'): 5,  (True, 'O'): 6,  (True, 'P'): 7
}

class Voxelizer:
    def __init__(self, box_size=20.0, voxel_size=1.0, sigma_factor=0.5, cutoff_offset=0.5):
        """
        Args:
            box_size: Total edge length of cubic box in Angstroms (default 20.0 A)
            voxel_size: Edge length of each voxel in Angstroms (default 1.0 A -> 20x20x20)
            sigma_factor: Factor to multiply vdW radius to get Gaussian sigma (default 0.5)
            cutoff_offset: Margin added to vdW radius for density calculation (default 0.5 A)
        """
        self.box_size = float(box_size)
        self.voxel_size = float(voxel_size)
        self.sigma_factor = float(sigma_factor)
        self.cutoff_offset = float(cutoff_offset)

        self.num_voxels = int(round(self.box_size / self.voxel_size))
        self.num_channels = len(CHANNEL_NAMES)

        # 1D grid coordinates centered at 0: e.g. [-9.5, -8.5, ..., 8.5, 9.5]
        half_box = self.box_size / 2.0
        self.coords_1d = np.linspace(-half_box + self.voxel_size / 2.0,
                                     half_box - self.voxel_size / 2.0,
                                     self.num_voxels)
        # 3D coordinate meshgrid for fast vectorization: shape (N, N, N, 3)
        X, Y, Z = np.meshgrid(self.coords_1d, self.coords_1d, self.coords_1d, indexing='ij')
        self.grid_coords = np.stack([X, Y, Z], axis=-1)

    def voxelize_atoms(self, atoms, center_coord):
        """
        Transforms list of atom dicts into an (8, N, N, N) float32 density tensor.
        Each atom dict must have: 'element', 'coord', 'is_dna'
        """
        grid = np.zeros((self.num_channels, self.num_voxels, self.num_voxels, self.num_voxels), dtype=np.float32)
        half_box = self.box_size / 2.0

        for atom in atoms:
            elem = atom['element'].upper()
            if elem == 'H':
                continue
            is_dna = bool(atom.get('is_dna', False))
            ch_idx = CHANNEL_MAP.get((is_dna, elem), None)
            if ch_idx is None:
                continue

            # Position relative to CA center
            rel_coord = atom['coord'] - center_coord
            r_vdw = VDW_RADII.get(elem, 1.70)
            cutoff = r_vdw + self.cutoff_offset

            # Check if atom is outside bounding box + cutoff
            if np.any(np.abs(rel_coord) > (half_box + cutoff)):
                continue

            sigma = r_vdw * self.sigma_factor
            two_sigma_sq = 2.0 * (sigma ** 2)

            # Find bounding voxel indices for this atom to avoid scanning full grid
            min_idx = np.clip(np.floor((rel_coord - cutoff + half_box) / self.voxel_size).astype(int), 0, self.num_voxels - 1)
            max_idx = np.clip(np.ceil((rel_coord + cutoff + half_box) / self.voxel_size).astype(int), 0, self.num_voxels - 1)

            sub_grid_coords = self.grid_coords[min_idx[0]:max_idx[0]+1,
                                               min_idx[1]:max_idx[1]+1,
                                               min_idx[2]:max_idx[2]+1]

            diffs = sub_grid_coords - rel_coord
            dist_sq = np.sum(diffs ** 2, axis=-1)

            # Gaussian density within cutoff
            mask = dist_sq <= (cutoff ** 2)
            densities = np.exp(-dist_sq / two_sigma_sq) * mask

            grid[ch_idx,
                 min_idx[0]:max_idx[0]+1,
                 min_idx[1]:max_idx[1]+1,
                 min_idx[2]:max_idx[2]+1] += densities.astype(np.float32)

        return grid

    def build_sample_representations(self, wt_atoms, mut_atoms, center_coord):
        """
        Builds all 4 representations:
        1. V_wt: Wild-type complex density tensor
        2. V_mut: Mutant complex density tensor
        3. V_diff: Mutant - Wild-type difference tensor
        """
        v_wt = self.voxelize_atoms(wt_atoms, center_coord)
        v_mut = self.voxelize_atoms(mut_atoms, center_coord)
        v_diff = v_mut - v_wt
        return v_wt, v_mut, v_diff

def save_voxel_cache(cache_dir, entry_id, v_wt, v_mut, v_diff):
    """Saves compressed voxel arrays to disk as float16 for efficiency."""
    os.makedirs(cache_dir, exist_ok=True)
    out_file = os.path.join(cache_dir, f"{entry_id}.npz")
    np.savez_compressed(
        out_file,
        v_wt=v_wt.astype(np.float16),
        v_mut=v_mut.astype(np.float16),
        v_diff=v_diff.astype(np.float16)
    )
    return out_file

def load_voxel_cache(cache_dir, entry_id):
    """Loads voxel arrays from disk and casts to float32."""
    in_file = os.path.join(cache_dir, f"{entry_id}.npz")
    if not os.path.exists(in_file):
        return None, None, None
    data = np.load(in_file)
    v_wt = data['v_wt'].astype(np.float32)
    v_mut = data['v_mut'].astype(np.float32)
    v_diff = data['v_diff'].astype(np.float32)
    return v_wt, v_mut, v_diff
