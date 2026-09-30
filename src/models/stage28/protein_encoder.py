"""
Stage 28 — Protein Encoder
===========================
Encodes protein residue state (WT and MUT) into a recognition embedding P_i.

Inputs per mutation:
    - amino acid identity (one-hot or embedding, 20 dim)
    - physicochemical delta features (delta_charge, delta_hydropathy, etc.)
    - ESM-2 embedding features (128 dim, available in dataset)
    - topological features (distance to interface, contact density, etc.)
    - secondary structure proxy features (from dataset topology columns)

The encoder produces:
    P_wt:   WT protein recognition embedding (prot_latent dim)
    P_mut:  MUT protein recognition embedding (prot_latent dim)

SIGN CONVENTION: ΔΔG_project = ΔG_WT - ΔG_MUT (positive = destabilizing mutation)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, Dict

# ─────────────────────────────────────────────────────────────────────────────
# Amino acid lookup tables
# ─────────────────────────────────────────────────────────────────────────────

AA_ONELETTER = list("ACDEFGHIKLMNPQRSTVWY")  # 20 standard AAs
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ONELETTER)}

# Physicochemical properties (for constructing WT/MUT state separately)
AA_PROPERTIES = {
    # (charge, hydropathy, volume, hb_donors, hb_acceptors, aromaticity)
    'A': (0,  1.8,  88.6, 1, 1, 0),
    'C': (0,  2.5, 108.5, 1, 1, 0),
    'D': (-1,-3.5, 111.1, 1, 4, 0),
    'E': (-1,-3.5, 138.4, 1, 4, 0),
    'F': (0,  2.8, 189.9, 1, 1, 1),
    'G': (0, -0.4,  60.1, 1, 1, 0),
    'H': (1, -3.2, 153.2, 2, 3, 1),
    'I': (0,  4.5, 166.7, 1, 1, 0),
    'K': (1, -3.9, 168.6, 3, 1, 0),
    'L': (0,  3.8, 166.7, 1, 1, 0),
    'M': (0,  1.9, 162.9, 1, 1, 0),
    'N': (0, -3.5, 114.1, 3, 3, 0),
    'P': (0, -1.6, 112.7, 0, 1, 0),
    'Q': (0, -3.5, 143.8, 3, 3, 0),
    'R': (1, -4.5, 173.4, 5, 3, 0),
    'S': (0, -0.8,  89.0, 2, 2, 0),
    'T': (0, -0.7, 116.1, 2, 2, 0),
    'V': (0,  4.2, 140.0, 1, 1, 0),
    'W': (0, -0.9, 227.8, 2, 1, 1),
    'Y': (0, -1.3, 193.6, 2, 2, 1),
}

def aa_to_phys_tensor(aa_list: list, device='cpu') -> torch.Tensor:
    """
    Convert a list of single-letter AA codes to their physicochemical property vectors.
    Returns: (N, 6) tensor
    """
    props = []
    for aa in aa_list:
        aa = aa.upper().strip()
        if aa in AA_PROPERTIES:
            props.append(list(AA_PROPERTIES[aa]))
        else:
            props.append([0.0] * 6)
    return torch.tensor(props, dtype=torch.float32, device=device)


def aa_to_onehot(aa_list: list, device='cpu') -> torch.Tensor:
    """
    Convert a list of single-letter AA codes to one-hot encodings.
    Returns: (N, 20) tensor
    """
    idxs = [AA_TO_IDX.get(aa.upper().strip(), 0) for aa in aa_list]
    out = torch.zeros(len(idxs), 20, device=device)
    for i, idx in enumerate(idxs):
        out[i, idx] = 1.0
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Feature Assembler
# ─────────────────────────────────────────────────────────────────────────────

# Define which dataset columns constitute the "protein recognition input" 
# These must be available in BOTH train and benchmark datasets.

PHYS_DELTA_COLS = [
    'bio_delta_mw',
    'bio_delta_volume',
    'bio_delta_charge',
    'bio_delta_pi',
    'bio_delta_hydropathy',
    'bio_delta_hb_donors',
    'bio_delta_hb_acceptors',
    'bio_delta_aromaticity',
    'bio_delta_polarity',
    'bio_is_charge_flip',
    'bio_is_aromatic_lost',
    'bio_is_aromatic_gained',
    'bio_is_proline_mutation',
    'bio_is_glycine_mutation',
]

TOPO_COLS = [
    'topo_dist_to_interface_A',
    'topo_interface_contact_density',
    'topo_is_core',
    'topo_is_rim',
    'topo_is_non_interface',
    'topo_b_factor_zscore',
]

DNA_CONTACT_COLS = [
    'delta_prot_dna_hbonds',
    'wt_prot_dna_hbonds',
    'mut_prot_dna_hbonds',
    'edge_count_protein_dna',
    'bio_dna_major_groove_don_acc_change',
    'bio_dna_minor_groove_don_acc_change',
    'bio_dna_delta_wc_hbonds',
    'bio_dna_is_transversion',
    'bio_dna_is_transition',
]

GEO_COLS = [
    'topo_dist_to_interface_A',
    'edge_count_protein_dna',
    'delta_prot_dna_hbonds',
    'topo_interface_contact_density',
]

ESM_COLS = [f'esm_feat_{i}' for i in range(128)]

# Consolidated protein feature columns
PROTEIN_FEATURE_COLS = PHYS_DELTA_COLS + TOPO_COLS + DNA_CONTACT_COLS

N_PHYS_DELTA = len(PHYS_DELTA_COLS)         # 14
N_TOPO = len(TOPO_COLS)                      # 6
N_DNA_CONTACT = len(DNA_CONTACT_COLS)        # 9
N_PROTEIN_FEATURES = len(PROTEIN_FEATURE_COLS)  # 29
N_ESM = 128
N_GEO = len(GEO_COLS)                        # 4


def extract_protein_features(df, fill_missing=0.0):
    """
    Extract protein physicochemical + topology + DNA-contact features from dataframe.
    Returns: (N, N_PROTEIN_FEATURES) numpy array
    """
    arrays = []
    for col in PROTEIN_FEATURE_COLS:
        if col in df.columns:
            vals = df[col].values.astype(np.float32)
            vals = np.nan_to_num(vals, nan=fill_missing)
        else:
            vals = np.full(len(df), fill_missing, dtype=np.float32)
        arrays.append(vals)
    return np.stack(arrays, axis=1)


def extract_esm_features(df, fill_missing=0.0):
    """
    Extract ESM-2 128-dim features from dataframe.
    Returns: (N, 128) numpy array
    """
    arrays = []
    for col in ESM_COLS:
        if col in df.columns:
            vals = df[col].values.astype(np.float32)
            vals = np.nan_to_num(vals, nan=fill_missing)
        else:
            vals = np.full(len(df), fill_missing, dtype=np.float32)
        arrays.append(vals)
    return np.stack(arrays, axis=1)


def extract_geo_features(df, fill_missing=0.0):
    """
    Extract geometric features for contact attention.
    Returns: (N, N_GEO) numpy array
    """
    arrays = []
    for col in GEO_COLS:
        if col in df.columns:
            vals = df[col].values.astype(np.float32)
            vals = np.nan_to_num(vals, nan=fill_missing)
        else:
            vals = np.full(len(df), fill_missing, dtype=np.float32)
        arrays.append(vals)
    return np.stack(arrays, axis=1)


def extract_wt_aa_onehot(df):
    """Extract WT amino acid one-hot encoding from wt_entity column."""
    aa_list = df['wt_entity'].fillna('G').tolist()
    return aa_to_onehot(aa_list).numpy()


def extract_mut_aa_onehot(df):
    """Extract MUT amino acid one-hot encoding from mut_entity column."""
    aa_list = df['mut_entity'].fillna('G').tolist()
    return aa_to_onehot(aa_list).numpy()


def extract_wt_aa_phys(df):
    """Extract WT amino acid physicochemical properties."""
    aa_list = df['wt_entity'].fillna('G').tolist()
    return aa_to_phys_tensor(aa_list).numpy()


def extract_mut_aa_phys(df):
    """Extract MUT amino acid physicochemical properties."""
    aa_list = df['mut_entity'].fillna('G').tolist()
    return aa_to_phys_tensor(aa_list).numpy()


# ─────────────────────────────────────────────────────────────────────────────
# Protein Encoder Module
# ─────────────────────────────────────────────────────────────────────────────

# Total protein input = WT_phys(6) + MUT_phys(6) + phys_delta(14) + topo(6) + dna_contact(9) + esm(128) = 169
# For each state (WT or MUT), we use: aa_phys(6) + delta_features(29) + esm(128) = 163
# We keep delta features as shared context.
PROT_STATE_DIM = 6 + N_PROTEIN_FEATURES + N_ESM  # 163


class ProteinBranchEncoder(nn.Module):
    """
    Encodes a protein residue state (WT or MUT) into a latent recognition embedding.
    
    Input:
        aa_phys: (N, 6) amino acid physicochemical properties for this state
        delta_features: (N, N_PROTEIN_FEATURES) shared delta/structural features
        esm: (N, N_ESM) ESM features for this state

    Output:
        P: (N, prot_latent) recognition embedding
    """

    def __init__(
        self,
        aa_phys_dim: int = 6,
        delta_dim: int = N_PROTEIN_FEATURES,
        esm_dim: int = N_ESM,
        hidden1: int = 128,
        hidden2: int = 64,
        prot_latent: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        in_dim = aa_phys_dim + delta_dim + esm_dim

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.GELU(),
            nn.Linear(hidden2, prot_latent),
        )

    def forward(
        self,
        aa_phys: torch.Tensor,      # (N, 6)
        delta_features: torch.Tensor,  # (N, N_PROTEIN_FEATURES)
        esm: torch.Tensor,          # (N, N_ESM)
    ) -> torch.Tensor:
        x = torch.cat([aa_phys, delta_features, esm], dim=-1)
        return self.net(x)
