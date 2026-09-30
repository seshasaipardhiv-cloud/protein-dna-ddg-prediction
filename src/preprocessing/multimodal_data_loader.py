"""
Multimodal Data Loader: Combines 3D Voxel Grids with 29 Tabular Biophysical Features.
Strict in-fold StandardScaler normalization to prevent any data leakage.
"""

import os
import csv
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

from src.preprocessing.voxelizer import load_voxel_cache

TABULAR_FEATURE_COLS = [
    'N_contacts_total', 'N_contacts_CC', 'N_contacts_CN', 'N_contacts_CO',
    'N_contacts_NN', 'N_contacts_NO', 'N_contacts_OO', 'N_contacts_CP',
    'N_contacts_NP', 'N_contacts_OP', 'E_contact_potential',
    'N_HB_sidechain', 'N_HB_backbone', 'RSA_complex', 'RSA_free',
    'Delta_ASA_binding', 'SS_Helix', 'SS_Sheet', 'SS_Turn', 'SS_Coil',
    'Delta_Hydropathy', 'Delta_Volume', 'Delta_Charge', 'Delta_pI',
    'Delta_MW', 'RIN_Closeness', 'RIN_Degree', 'RIN_Betweenness',
    'DNA_IsDoubleStranded'
]

def load_tabular_features(csv_path="data/processed/pda_mutpred_feature_matrix.csv"):
    """Loads and maps the 29 engineered biophysical features by Entry_ID."""
    feat_dict = {}
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            eid = row['Entry_ID']
            vals = []
            for col in TABULAR_FEATURE_COLS:
                v = row.get(col, 0.0)
                try:
                    vals.append(float(v) if v != '' and v is not None else 0.0)
                except ValueError:
                    vals.append(0.0)
            feat_dict[eid] = np.array(vals, dtype=np.float32)
    return feat_dict

class MultimodalProteinDNADataset(Dataset):
    def __init__(self, records, voxel_dir, tab_features_dict, mode='diff',
                 scaler=None, fit_scaler=False, preload=True, augment=False):
        """
        Args:
            records: list of dicts with 'Entry_ID', 'DeltaDeltaG'
            voxel_dir: path where {Entry_ID}.npz files reside
            tab_features_dict: dict mapping Entry_ID -> np.array(29,)
            mode: 'diff', 'wt', 'mut', 'wt_and_mut', 'protein_only'
            scaler: fitted StandardScaler or None
            fit_scaler: if True, fits scaler on these records
            preload: if True, loads all voxels into RAM
            augment: if True, applies random 3D rotations
        """
        self.records = records
        self.voxel_dir = voxel_dir
        self.tab_features_dict = tab_features_dict
        self.mode = mode.lower()
        self.augment = augment

        # Prepare tabular matrix
        raw_tab = np.array([
            self.tab_features_dict.get(r['Entry_ID'], np.zeros(len(TABULAR_FEATURE_COLS), dtype=np.float32))
            for r in self.records
        ], dtype=np.float32)

        if fit_scaler:
            self.scaler = StandardScaler()
            self.scaled_tab = self.scaler.fit_transform(raw_tab).astype(np.float32)
        elif scaler is not None:
            self.scaler = scaler
            self.scaled_tab = self.scaler.transform(raw_tab).astype(np.float32)
        else:
            self.scaler = None
            self.scaled_tab = raw_tab

        # Preload voxels into memory
        self.data_cache = {}
        if preload:
            for r in self.records:
                eid = r['Entry_ID']
                v_wt, v_mut, v_diff = load_voxel_cache(self.voxel_dir, eid)
                if v_wt is not None:
                    self.data_cache[eid] = (v_wt, v_mut, v_diff)

    def __len__(self):
        return len(self.records)

    def _get_voxel_tensor(self, eid):
        if eid in self.data_cache:
            v_wt, v_mut, v_diff = self.data_cache[eid]
        else:
            v_wt, v_mut, v_diff = load_voxel_cache(self.voxel_dir, eid)
            if v_wt is None:
                return np.zeros((8, 20, 20, 20), dtype=np.float32)

        if self.mode == 'diff':
            return v_diff.copy()
        elif self.mode == 'wt':
            return v_wt.copy()
        elif self.mode == 'mut':
            return v_mut.copy()
        elif self.mode == 'wt_and_mut':
            return np.concatenate([v_wt, v_mut], axis=0)
        elif self.mode == 'protein_only':
            out = v_diff.copy()
            out[4:8] = 0.0
            return out
        else:
            return v_diff.copy()

    def _augment_3d(self, tensor):
        planes = [(1, 2), (2, 3), (1, 3)]
        plane = random.choice(planes)
        k = random.randint(0, 3)
        if k > 0:
            tensor = np.rot90(tensor, k=k, axes=plane).copy()
        return tensor

    def __getitem__(self, idx):
        rec = self.records[idx]
        eid = rec['Entry_ID']
        vox = self._get_voxel_tensor(eid)
        if self.augment:
            vox = self._augment_3d(vox)

        x_voxel = torch.from_numpy(vox).float()
        x_tab = torch.from_numpy(self.scaled_tab[idx]).float()
        y = torch.tensor(float(rec['DeltaDeltaG']), dtype=torch.float32)

        return x_voxel, x_tab, y, eid
