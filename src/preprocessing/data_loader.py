"""
PyTorch Dataset and DataLoader for Protein-DNA Mutation Voxel Representations.
Supports modes: 'diff', 'wt', 'mut', 'wt_and_mut', 'protein_only'.
Supports in-memory caching and random 3D rotation data augmentation during training.
"""

import os
import random
import numpy as np

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
except ImportError:
    torch = None
    Dataset = object
    DataLoader = None

from src.preprocessing.voxelizer import load_voxel_cache

if torch is not None:
    class ProteinDNAVoxelDataset(Dataset):
        def __init__(self, records, voxel_dir, mode='diff', preload=True, augment=False):
            """
            Args:
                records: list of dicts containing 'Entry_ID', 'DeltaDeltaG', 'PDB', 'Structure_State'
                voxel_dir: path where {Entry_ID}.npz files reside
                mode: 'diff', 'wt', 'mut', 'wt_and_mut', 'protein_only'
                preload: if True, loads all arrays into RAM
                augment: if True, applies random 3D rotations during __getitem__
            """
            self.records = records
            self.voxel_dir = voxel_dir
            self.mode = mode.lower()
            self.preload = preload
            self.augment = augment

            self.data_cache = {}
            if self.preload:
                for r in self.records:
                    eid = r['Entry_ID']
                    v_wt, v_mut, v_diff = load_voxel_cache(self.voxel_dir, eid)
                    if v_wt is not None:
                        self.data_cache[eid] = (v_wt, v_mut, v_diff)

        def __len__(self):
            return len(self.records)

        def _get_tensor(self, eid):
            if eid in self.data_cache:
                v_wt, v_mut, v_diff = self.data_cache[eid]
            else:
                v_wt, v_mut, v_diff = load_voxel_cache(self.voxel_dir, eid)
                if v_wt is None:
                    # Fallback zero tensor if missing
                    return np.zeros((8, 20, 20, 20), dtype=np.float32)

            if self.mode == 'diff':
                return v_diff.copy()
            elif self.mode == 'wt':
                return v_wt.copy()
            elif self.mode == 'mut':
                return v_mut.copy()
            elif self.mode == 'wt_and_mut':
                return np.concatenate([v_wt, v_mut], axis=0) # shape (16, 20, 20, 20)
            elif self.mode == 'protein_only':
                out = v_diff.copy()
                out[4:8] = 0.0  # Zero out DNA channels (C, N, O, P)
                return out
            elif self.mode == 'dna_only':
                out = v_diff.copy()
                out[0:4] = 0.0  # Zero out Protein channels (C, N, O, S)
                return out
            else:
                return v_diff.copy()

        def _augment_3d(self, tensor):
            """Random 90-degree rotations in 3D spatial dimensions (1, 2, 3)."""
            # Pick a random plane out of (1, 2), (2, 3), (1, 3)
            planes = [(1, 2), (2, 3), (1, 3)]
            plane = random.choice(planes)
            k = random.randint(0, 3)
            if k > 0:
                tensor = np.rot90(tensor, k=k, axes=plane).copy()
            return tensor

        def __getitem__(self, idx):
            rec = self.records[idx]
            eid = rec['Entry_ID']
            tensor = self._get_tensor(eid)

            if self.augment:
                tensor = self._augment_3d(tensor)

            target = float(rec['DeltaDeltaG'])
            x = torch.from_numpy(tensor).float()
            y = torch.tensor(target, dtype=torch.float32)

            return x, y, eid
else:
    class ProteinDNAVoxelDataset:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for ProteinDNAVoxelDataset.")
