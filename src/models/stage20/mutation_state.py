"""
Stage 20 - Mutation State Representation
========================================
Builds structured mutation state vectors x_i:
  - WT / MUT identity and chemistry (charge, hydrophobicity, volume, aromaticity, polarity)
  - Physicochemical distance and mutation magnitude
  - Local sequence and structure context
  - Interface environment and structural novelty distance
  - Operational champion baseline prediction
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional

# Standard 20 amino acids
AA_LIST = ['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
           'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL']
AA_1TO3 = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}
AA_3TO1 = {v: k for k, v in AA_1TO3.items()}

# DNA bases
DNA_LIST = ['DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T']

# Physicochemical scales (Kyte-Doolittle hydrophobicity, volume in A^3, net charge at pH 7.0)
AA_PROPERTIES = {
    'ALA': {'charge': 0.0, 'hydro': 1.8, 'vol': 67.0, 'aromatic': 0.0, 'polarity': 0.0, 'hbond_donors': 1, 'hbond_acceptors': 1},
    'ARG': {'charge': 1.0, 'hydro': -4.5, 'vol': 148.0, 'aromatic': 0.0, 'polarity': 1.0, 'hbond_donors': 5, 'hbond_acceptors': 1},
    'ASN': {'charge': 0.0, 'hydro': -3.5, 'vol': 96.0, 'aromatic': 0.0, 'polarity': 1.0, 'hbond_donors': 2, 'hbond_acceptors': 2},
    'ASP': {'charge': -1.0, 'hydro': -3.5, 'vol': 91.0, 'aromatic': 0.0, 'polarity': 1.0, 'hbond_donors': 1, 'hbond_acceptors': 3},
    'CYS': {'charge': 0.0, 'hydro': 2.5, 'vol': 86.0, 'aromatic': 0.0, 'polarity': 0.0, 'hbond_donors': 1, 'hbond_acceptors': 1},
    'GLN': {'charge': 0.0, 'hydro': -3.5, 'vol': 114.0, 'aromatic': 0.0, 'polarity': 1.0, 'hbond_donors': 2, 'hbond_acceptors': 2},
    'GLU': {'charge': -1.0, 'hydro': -3.5, 'vol': 109.0, 'aromatic': 0.0, 'polarity': 1.0, 'hbond_donors': 1, 'hbond_acceptors': 3},
    'GLY': {'charge': 0.0, 'hydro': -0.4, 'vol': 48.0, 'aromatic': 0.0, 'polarity': 0.0, 'hbond_donors': 1, 'hbond_acceptors': 1},
    'HIS': {'charge': 0.1, 'hydro': -3.2, 'vol': 118.0, 'aromatic': 1.0, 'polarity': 1.0, 'hbond_donors': 2, 'hbond_acceptors': 2},
    'ILE': {'charge': 0.0, 'hydro': 4.5, 'vol': 124.0, 'aromatic': 0.0, 'polarity': 0.0, 'hbond_donors': 1, 'hbond_acceptors': 1},
    'LEU': {'charge': 0.0, 'hydro': 3.8, 'vol': 124.0, 'aromatic': 0.0, 'polarity': 0.0, 'hbond_donors': 1, 'hbond_acceptors': 1},
    'LYS': {'charge': 1.0, 'hydro': -3.9, 'vol': 135.0, 'aromatic': 0.0, 'polarity': 1.0, 'hbond_donors': 3, 'hbond_acceptors': 1},
    'MET': {'charge': 0.0, 'hydro': 1.9, 'vol': 124.0, 'aromatic': 0.0, 'polarity': 0.0, 'hbond_donors': 1, 'hbond_acceptors': 1},
    'PHE': {'charge': 0.0, 'hydro': 2.8, 'vol': 135.0, 'aromatic': 1.0, 'polarity': 0.0, 'hbond_donors': 1, 'hbond_acceptors': 1},
    'PRO': {'charge': 0.0, 'hydro': -1.6, 'vol': 90.0, 'aromatic': 0.0, 'polarity': 0.0, 'hbond_donors': 0, 'hbond_acceptors': 1},
    'SER': {'charge': 0.0, 'hydro': -0.8, 'vol': 73.0, 'aromatic': 0.0, 'polarity': 1.0, 'hbond_donors': 2, 'hbond_acceptors': 2},
    'THR': {'charge': 0.0, 'hydro': -0.7, 'vol': 93.0, 'aromatic': 0.0, 'polarity': 1.0, 'hbond_donors': 2, 'hbond_acceptors': 2},
    'TRP': {'charge': 0.0, 'hydro': -0.9, 'vol': 163.0, 'aromatic': 1.0, 'polarity': 0.0, 'hbond_donors': 2, 'hbond_acceptors': 1},
    'TYR': {'charge': 0.0, 'hydro': -1.3, 'vol': 141.0, 'aromatic': 1.0, 'polarity': 1.0, 'hbond_donors': 2, 'hbond_acceptors': 2},
    'VAL': {'charge': 0.0, 'hydro': 4.2, 'vol': 105.0, 'aromatic': 0.0, 'polarity': 0.0, 'hbond_donors': 1, 'hbond_acceptors': 1},
}

# Simplified DNA base properties
DNA_PROPERTIES = {
    'DA': {'charge': -1.0, 'hydro': 0.0, 'vol': 110.0, 'aromatic': 1.0, 'polarity': 1.0, 'purine': 1.0},
    'DG': {'charge': -1.0, 'hydro': -0.5, 'vol': 115.0, 'aromatic': 1.0, 'polarity': 1.0, 'purine': 1.0},
    'DC': {'charge': -1.0, 'hydro': -0.2, 'vol': 95.0, 'aromatic': 1.0, 'polarity': 1.0, 'purine': 0.0},
    'DT': {'charge': -1.0, 'hydro': 0.2, 'vol': 100.0, 'aromatic': 1.0, 'polarity': 1.0, 'purine': 0.0},
    'A': {'charge': -1.0, 'hydro': 0.0, 'vol': 110.0, 'aromatic': 1.0, 'polarity': 1.0, 'purine': 1.0},
    'G': {'charge': -1.0, 'hydro': -0.5, 'vol': 115.0, 'aromatic': 1.0, 'polarity': 1.0, 'purine': 1.0},
    'C': {'charge': -1.0, 'hydro': -0.2, 'vol': 95.0, 'aromatic': 1.0, 'polarity': 1.0, 'purine': 0.0},
    'T': {'charge': -1.0, 'hydro': 0.2, 'vol': 100.0, 'aromatic': 1.0, 'polarity': 1.0, 'purine': 0.0},
}

def canonicalize_entity(ent: str) -> str:
    """Canonicalize 1-letter or 3-letter AA or DNA base string."""
    ent = ent.strip().upper()
    if ent in AA_1TO3:
        return AA_1TO3[ent]
    if ent in AA_PROPERTIES:
        return ent
    if ent in DNA_PROPERTIES:
        return ent
    if len(ent) == 1 and ent in DNA_PROPERTIES:
        return ent
    return 'ALA'  # fallback

def get_entity_properties(ent: str) -> np.ndarray:
    """Return 6-dim physicochemical property vector for an AA or DNA base."""
    canon = canonicalize_entity(ent)
    if canon in AA_PROPERTIES:
        p = AA_PROPERTIES[canon]
        return np.array([p['charge'], p['hydro'] / 5.0, p['vol'] / 150.0, p['aromatic'], p['polarity'], p['hbond_donors'] / 5.0], dtype=np.float32)
    elif canon in DNA_PROPERTIES:
        p = DNA_PROPERTIES[canon]
        return np.array([p['charge'], p['hydro'] / 5.0, p['vol'] / 150.0, p['aromatic'], p['polarity'], p['purine']], dtype=np.float32)
    else:
        return np.zeros(6, dtype=np.float32)

def compute_physicochemical_deltas(wt_ent: str, mut_ent: str) -> Tuple[np.ndarray, float]:
    """
    Computes delta properties:
      [delta_charge, delta_hydro, delta_vol, delta_aromatic, delta_polarity, delta_hbond]
      and overall mutation magnitude.
    """
    p_wt = get_entity_properties(wt_ent)
    p_mut = get_entity_properties(mut_ent)
    delta = p_mut - p_wt
    magnitude = float(np.linalg.norm(delta))
    return delta, magnitude

def compute_structural_novelty(x_local: np.ndarray, train_centroid: np.ndarray, train_std: np.ndarray) -> np.ndarray:
    """Computes z-scored distance to training distribution centroid."""
    std_safe = np.where(train_std < 1e-6, 1.0, train_std)
    norm_diff = (x_local - train_centroid) / std_safe
    novelty = np.sqrt(np.mean(norm_diff ** 2, axis=-1, keepdims=True))
    return novelty.astype(np.float32)

class StructuredMutationStateBuilder:
    """
    Assembles the structured mutation state vector x_i:
      - WT properties (6 dim)
      - MUT properties (6 dim)
      - Delta properties (6 dim)
      - Mutation magnitude (1 dim)
      - Is protein flag (1 dim)
      - Local structure context (e.g. 48 dim)
      - Interface context features (8 dim)
      - Structural novelty score (1 dim)
      - Operational champion prediction (1 dim)
    Total dimension: 6 + 6 + 6 + 1 + 1 + 48 + 8 + 1 + 1 = 78 dimensions.
    """
    def __init__(self, train_centroid: Optional[np.ndarray] = None, train_std: Optional[np.ndarray] = None):
        self.train_centroid = train_centroid
        self.train_std = train_std

    def fit_reference(self, local_feats: np.ndarray):
        """Fit training distribution centroid and std for novelty scoring."""
        self.train_centroid = np.mean(local_feats, axis=0, keepdims=True)
        self.train_std = np.std(local_feats, axis=0, keepdims=True) + 1e-6

    def build_features(
        self,
        df: pd.DataFrame,
        local_geom: np.ndarray,
        champ_preds: np.ndarray,
        interface_feats: Optional[np.ndarray] = None
    ) -> np.ndarray:
        N = len(df)
        assert len(local_geom) == N, f"Local geom length mismatch: {len(local_geom)} vs {N}"
        assert len(champ_preds) == N, f"Champ preds length mismatch: {len(champ_preds)} vs {N}"

        # 1. WT/MUT Chemistry
        wt_props = []
        mut_props = []
        deltas = []
        magnitudes = []
        is_protein_flags = []

        for idx, row in df.iterrows():
            wt = str(row.get('wt_entity', row.get('WT_entity', 'ALA')))
            mut = str(row.get('mut_entity', row.get('MUT_entity', 'ALA')))
            m_class = row.get('mutation_class', None)
            if pd.isna(m_class):
                m_class = row.get('mutation_type', 'protein')
            m_class = str(m_class).lower()
            is_prot = 1.0 if 'dna' not in m_class else 0.0

            p_wt = get_entity_properties(wt)
            p_mut = get_entity_properties(mut)
            delta, mag = compute_physicochemical_deltas(wt, mut)

            wt_props.append(p_wt)
            mut_props.append(p_mut)
            deltas.append(delta)
            magnitudes.append([mag])
            is_protein_flags.append([is_prot])

        wt_props = np.array(wt_props, dtype=np.float32)       # (N, 6)
        mut_props = np.array(mut_props, dtype=np.float32)     # (N, 6)
        deltas = np.array(deltas, dtype=np.float32)           # (N, 6)
        magnitudes = np.array(magnitudes, dtype=np.float32)   # (N, 1)
        is_protein_flags = np.array(is_protein_flags, dtype=np.float32) # (N, 1)

        # 2. Local structure context
        if local_geom.ndim == 1:
            local_geom = local_geom[:, None]
        if local_geom.shape[1] > 48:
            local_geom_slice = local_geom[:, :48]
        elif local_geom.shape[1] < 48:
            pad = np.zeros((N, 48 - local_geom.shape[1]), dtype=np.float32)
            local_geom_slice = np.hstack([local_geom, pad])
        else:
            local_geom_slice = local_geom.astype(np.float32)

        # 3. Interface context features
        if interface_feats is None or interface_feats.shape[1] == 0:
            interface_feats = np.zeros((N, 8), dtype=np.float32)
        elif interface_feats.shape[1] > 8:
            interface_feats = interface_feats[:, :8].astype(np.float32)
        elif interface_feats.shape[1] < 8:
            pad = np.zeros((N, 8 - interface_feats.shape[1]), dtype=np.float32)
            interface_feats = np.hstack([interface_feats, pad]).astype(np.float32)

        # 4. Structural Novelty Score
        if self.train_centroid is not None and self.train_std is not None:
            novelty = compute_structural_novelty(local_geom_slice, self.train_centroid, self.train_std)
        else:
            novelty = np.zeros((N, 1), dtype=np.float32)

        # 5. Champion Prediction
        champ_arr = np.asarray(champ_preds, dtype=np.float32).reshape(N, 1)

        # Assemble full structured state
        X_state = np.hstack([
            wt_props,          # 6
            mut_props,         # 6
            deltas,            # 6
            magnitudes,        # 1
            is_protein_flags,  # 1
            local_geom_slice,  # 48
            interface_feats,   # 8
            novelty,           # 1
            champ_arr          # 1
        ])
        return X_state.astype(np.float32)
