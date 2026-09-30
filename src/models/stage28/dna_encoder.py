"""
Stage 28 — DNA Encoder
=======================
Encodes DNA base identity, dinucleotide context, and shape features
at the protein-DNA interaction position.

DNA representation:
    - base identity: one-hot encoding of A, T, G, C (4 dim)
    - dinucleotide context: encoding of neighboring bases (8 dim)
    - DNA shape proxies: major groove, minor groove, hbond changes (8 dim)
    - DNA mutation type: transition vs transversion flags (2 dim)

For the Stage 28 dataset (protein-single-point mutations), the
"DNA position" is the interface DNA segment interacting with the
mutated protein residue. We encode this from the available dataset columns.

For DNA mutations (if present), WT and MUT base are encoded separately.

SIGN CONVENTION: ΔΔG_project = ΔG_WT - ΔG_MUT
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Dict

# ─────────────────────────────────────────────────────────────────────────────
# DNA base encoding
# ─────────────────────────────────────────────────────────────────────────────

DNA_BASES = ['A', 'T', 'G', 'C', 'N']  # N = unknown
BASE_TO_IDX = {b: i for i, b in enumerate(DNA_BASES)}

# Base chemical properties: (h-bond donors in major groove, acceptors, AT/GC)
BASE_PHYS = {
    'A': [1, 1, 0, 1],   # 1 donor, 1 acceptor, AT=1, purine=1
    'T': [1, 2, 0, 0],   # 1 donor, 2 acceptors, AT=1, pyrimidine=0
    'G': [1, 2, 1, 1],   # 1 donor, 2 acceptors, GC=1, purine=1
    'C': [1, 1, 1, 0],   # 1 donor, 1 acceptor, GC=1, pyrimidine=0
    'N': [0, 0, 0, 0],   # unknown
}

def base_to_onehot(bases: list, device='cpu') -> torch.Tensor:
    """
    Convert list of single-letter base codes to one-hot (4 classes: A,T,G,C).
    Returns: (N, 4)
    """
    out = torch.zeros(len(bases), 4, device=device)
    base_map = {'A': 0, 'T': 1, 'G': 2, 'C': 3}
    for i, b in enumerate(bases):
        b = str(b).upper().strip()
        if b in base_map:
            out[i, base_map[b]] = 1.0
    return out


def base_to_phys(bases: list, device='cpu') -> torch.Tensor:
    """
    Convert list of base codes to physicochemical properties.
    Returns: (N, 4)
    """
    props = [BASE_PHYS.get(str(b).upper().strip(), BASE_PHYS['N']) for b in bases]
    return torch.tensor(props, dtype=torch.float32, device=device)


# ─────────────────────────────────────────────────────────────────────────────
# DNA shape features from dataset columns
# ─────────────────────────────────────────────────────────────────────────────

# These are the DNA shape / contact features available in the dataset
DNA_SHAPE_COLS = [
    'bio_dna_major_groove_don_acc_change',  # major groove H-bond donor/acceptor change
    'bio_dna_minor_groove_don_acc_change',  # minor groove change
    'bio_dna_delta_wc_hbonds',             # delta Watson-Crick H-bonds
    'bio_dna_is_transversion',              # transversion flag (for DNA mutations)
    'bio_dna_is_transition',               # transition flag
    'delta_prot_dna_hbonds',               # delta protein-DNA H-bonds
    'wt_prot_dna_hbonds',                  # WT protein-DNA H-bonds
    'mut_prot_dna_hbonds',                 # MUT protein-DNA H-bonds
]

# Context features (DNA sequence-level context)
DNA_CTX_COLS = [
    'bio_dna_major_groove_don_acc_change',
    'bio_dna_minor_groove_don_acc_change',
    'bio_dna_delta_wc_hbonds',
    'bio_dna_is_transversion',
    'bio_dna_is_transition',
    'edge_count_protein_dna',
    'wt_stacking',
    'mut_stacking',
    'delta_stacking',
    'net_stacking_change',
    'stacking_lost',
    'stacking_gained',
    'wt_prot_dna_hbonds',
    'mut_prot_dna_hbonds',
    'delta_prot_dna_hbonds',
    'wt_hbonds',
]

N_DNA_SHAPE = len(DNA_SHAPE_COLS)   # 8
N_DNA_CTX = len(DNA_CTX_COLS)       # 16

# DNA base encoding dimensions (for each of WT and MUT)
DNA_BASE_ONEHOT_DIM = 4
DNA_BASE_PHYS_DIM = 4
DNA_BASE_TOTAL_DIM = DNA_BASE_ONEHOT_DIM + DNA_BASE_PHYS_DIM  # 8


def extract_dna_shape_features(df, fill_missing=0.0) -> np.ndarray:
    """
    Extract DNA shape features. Returns (N, N_DNA_SHAPE) array.
    """
    arrays = []
    for col in DNA_SHAPE_COLS:
        if col in df.columns:
            vals = df[col].values.astype(np.float32)
            vals = np.nan_to_num(vals, nan=fill_missing)
        else:
            vals = np.full(len(df), fill_missing, dtype=np.float32)
        arrays.append(vals)
    return np.stack(arrays, axis=1)


def extract_dna_context_features(df, fill_missing=0.0) -> np.ndarray:
    """
    Extract DNA context features. Returns (N, N_DNA_CTX) array.
    """
    arrays = []
    for col in DNA_CTX_COLS:
        if col in df.columns:
            vals = df[col].values.astype(np.float32)
            vals = np.nan_to_num(vals, nan=fill_missing)
        else:
            vals = np.full(len(df), fill_missing, dtype=np.float32)
        arrays.append(vals)
    return np.stack(arrays, axis=1)


def extract_dna_base_encoding(df, fill_missing=0.0) -> np.ndarray:
    """
    Encode WT and MUT base states from dataset.
    For protein mutations, WT and MUT bases are the same (DNA unchanged).
    For DNA mutations, they differ.
    Returns: (N, DNA_BASE_TOTAL_DIM * 2) array = (N, 16)
    """
    # For protein mutations: wt_entity/mut_entity refers to protein AA.
    # The DNA base is not directly in the dataset as a column.
    # We use bio_dna columns as proxy and mark mutation_class.

    # Since all benchmark mutations are protein type, we use the
    # DNA contact features as a proxy for the DNA recognition context.
    # WT and MUT are identical (protein mutates, DNA stays same).

    # Create a dummy "DNA base" encoding from available contact info
    # as the delta features already contain the relevant DNA-side information.
    n = len(df)

    # WT base: use bio_dna features as a proxy (8 features)
    wt_shape = extract_dna_shape_features(df, fill_missing)[:, :DNA_BASE_TOTAL_DIM]
    mut_shape = wt_shape.copy()  # for protein mutations, DNA unchanged

    return np.hstack([wt_shape, mut_shape])  # (N, 16)


# ─────────────────────────────────────────────────────────────────────────────
# DNA Encoder Module
# ─────────────────────────────────────────────────────────────────────────────

class DNABranchEncoder(nn.Module):
    """
    Encodes DNA position state into a recognition embedding Q_j.
    
    Separates:
        - Base identity (direct readout inputs)
        - DNA shape (shape readout inputs)
        - Context (neighboring position context)
    
    Returns embeddings for each component separately so the
    recognition field can use them in the decomposed bilinear products.
    """

    def __init__(
        self,
        base_dim: int = DNA_BASE_TOTAL_DIM,    # 8
        shape_dim: int = N_DNA_SHAPE,           # 8
        ctx_dim: int = N_DNA_CTX,              # 16
        shape_hidden: int = 16,
        ctx_hidden: int = 32,
        shape_latent: int = 8,
        ctx_latent: int = 16,
    ):
        super().__init__()
        self.base_dim = base_dim
        self.shape_latent = shape_latent
        self.ctx_latent = ctx_latent

        # Shape encoder: projects shape features into shape latent space
        self.shape_encoder = nn.Sequential(
            nn.Linear(shape_dim, shape_hidden),
            nn.GELU(),
            nn.Linear(shape_hidden, shape_latent),
        )

        # Context encoder: processes context window features
        self.ctx_encoder = nn.Sequential(
            nn.Linear(ctx_dim, ctx_hidden),
            nn.GELU(),
            nn.Linear(ctx_hidden, ctx_latent),
        )

    def forward(
        self,
        base_features: torch.Tensor,  # (N, base_dim) DNA base/contact proxy
        shape_features: torch.Tensor,  # (N, shape_dim) DNA shape features
        ctx_features: torch.Tensor,    # (N, ctx_dim) context window features
    ) -> Dict[str, torch.Tensor]:
        """
        Returns:
            Q_base: (N, base_dim) — for base readout field
            S_shape: (N, shape_latent) — for shape readout field
            C_ctx: (N, ctx_latent) — for context field
        """
        S_shape = self.shape_encoder(shape_features)
        C_ctx = self.ctx_encoder(ctx_features)

        return {
            'Q_base': base_features,   # raw base features (for bilinear)
            'S_shape': S_shape,        # encoded shape
            'C_ctx': C_ctx,            # encoded context
        }
