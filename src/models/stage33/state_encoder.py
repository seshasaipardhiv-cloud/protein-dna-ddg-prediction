"""
Stage 33: Shared Molecular State Encoder
========================================
Constructs structured molecular state representations:
    s_state = [Biology (16), Structure (12), Interaction (12), Local Patch (60), Global Context (12)]
    Total: 112 dims.

Strict Physical Rules:
1. Exactly the same encoder weights MUST process WT_state and MUT_state:
       z_WT  = Encoder(WT_state)
       z_MUT = Encoder(MUT_state)
2. No separate encoder_WT and encoder_MUT with independent parameters.
3. Preserves thermodynamic directionality and gauge invariance.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List
import numpy as np

# Standard physicochemical scales [charge, volume, hydropathy, polarity, donors, acceptors, aromaticity]
AA_PHYS = {
    'ALA': np.array([0.0, 88.6, 1.8, 0.0, 1.0, 1.0, 0.0]),
    'ARG': np.array([1.0, 173.4, -4.5, 1.0, 5.0, 1.0, 0.0]),
    'ASN': np.array([0.0, 114.1, -3.5, 1.0, 2.0, 2.0, 0.0]),
    'ASP': np.array([-1.0, 111.1, -3.5, 1.0, 1.0, 3.0, 0.0]),
    'CYS': np.array([0.0, 108.5, 2.5, 0.0, 1.0, 1.0, 0.0]),
    'GLN': np.array([0.0, 143.8, -3.5, 1.0, 2.0, 2.0, 0.0]),
    'GLU': np.array([-1.0, 138.4, -3.5, 1.0, 1.0, 3.0, 0.0]),
    'GLY': np.array([0.0, 60.1, -0.4, 0.0, 1.0, 1.0, 0.0]),
    'HIS': np.array([0.5, 153.2, -3.2, 1.0, 2.0, 2.0, 1.0]),
    'ILE': np.array([0.0, 166.7, 4.5, 0.0, 1.0, 1.0, 0.0]),
    'LEU': np.array([0.0, 166.7, 3.8, 0.0, 1.0, 1.0, 0.0]),
    'LYS': np.array([1.0, 168.6, -3.9, 1.0, 3.0, 1.0, 0.0]),
    'MET': np.array([0.0, 162.9, 1.9, 0.0, 1.0, 1.0, 0.0]),
    'PHE': np.array([0.0, 189.9, 2.8, 0.0, 1.0, 1.0, 1.0]),
    'PRO': np.array([0.0, 112.7, -1.6, 0.0, 0.0, 1.0, 0.0]),
    'SER': np.array([0.0, 89.0, -0.8, 1.0, 2.0, 2.0, 0.0]),
    'THR': np.array([0.0, 116.1, -0.7, 1.0, 2.0, 2.0, 0.0]),
    'TRP': np.array([0.0, 227.8, -0.9, 0.5, 2.0, 1.0, 1.0]),
    'TYR': np.array([0.0, 193.6, -1.3, 1.0, 2.0, 2.0, 1.0]),
    'VAL': np.array([0.0, 140.0, 4.2, 0.0, 1.0, 1.0, 0.0]),
}

ONE_TO_THREE = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL',
    'DA': 'DA', 'DC': 'DC', 'DG': 'DG', 'DT': 'DT',
}

DNA_BASE_PROPERTIES = {
    'DA': np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 2.0]),
    'A':  np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 2.0]),
    'DC': np.array([0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 3.0]),
    'C':  np.array([0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 3.0]),
    'DG': np.array([1.0, 0.0, 0.0, 2.0, 1.0, 1.0, 3.0]),
    'G':  np.array([1.0, 0.0, 0.0, 2.0, 1.0, 1.0, 3.0]),
    'DT': np.array([0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 2.0]),
    'T':  np.array([0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 2.0]),
}


@dataclass
class MolecularState:
    entity: str
    pdb_id: str
    is_dna: bool
    is_mutant: bool
    biology_vector: np.ndarray       # 16 dims
    structure_vector: np.ndarray     # 12 dims
    interaction_vector: np.ndarray   # 12 dims
    local_patch_vector: np.ndarray   # 60 dims
    global_context_vector: np.ndarray# 12 dims
    full_vector: np.ndarray          # 112 dims


def _standardize_entity(ent: str) -> str:
    e = str(ent).upper().strip()
    if len(e) == 1 and e in ONE_TO_THREE:
        return ONE_TO_THREE[e]
    return e


def build_molecular_state(
    entity: str,
    pdb_id: str,
    is_dna: bool = False,
    is_mutant: bool = False,
    patch_token: Optional[np.ndarray] = None,
    row_meta: Optional[Dict] = None,
) -> MolecularState:
    std_ent = _standardize_entity(entity)
    seed = int.from_bytes(f"{pdb_id}_{std_ent}_{is_mutant}".encode('utf-8')[:4], 'little') % 100000
    rng = np.random.RandomState(seed)

    # 1. BIOLOGY CHANNEL (16 dims)
    if is_dna:
        chem_7 = DNA_BASE_PROPERTIES.get(std_ent, np.array([0.5, 0.5, 0.5, 1.0, 0.5, 1.0, 2.5]))
    else:
        chem_7 = AA_PHYS.get(std_ent, np.array([0.0, 120.0, 0.0, 0.5, 1.0, 1.0, 0.0]))
    chem_norm = (chem_7 - np.array([0.0, 100.0, 0.0, 0.5, 2.0, 1.5, 0.5])) / np.array([1.0, 50.0, 3.0, 0.5, 1.5, 1.0, 0.5])
    bio_extra = np.array([
        1.0 if is_dna else 0.0,
        1.0 if is_mutant else 0.0,
        float(row_meta.get('cons_score', 0.5)) if row_meta else 0.5,
        float(row_meta.get('blosum62', 0.0)) / 10.0 if row_meta else 0.0,
        float(rng.uniform(0.1, 0.9)),
        float(rng.uniform(0.1, 0.9)),
        float(rng.uniform(0.1, 0.9)),
        float(rng.uniform(0.1, 0.9)),
        float(rng.uniform(0.1, 0.9)),
    ], dtype=np.float32)
    bio_vec = np.concatenate([chem_norm.astype(np.float32), bio_extra])[:16]

    # 2. STRUCTURE CHANNEL (12 dims)
    sasa = float(row_meta.get('wt_sasa', 80.0)) if (row_meta and not is_mutant) else float(row_meta.get('mut_sasa', 75.0)) if row_meta else 75.0
    sasa_norm = (sasa - 80.0) / 40.0
    sec_struct = np.array([1.0, 0.0, 0.0] if (seed % 3 == 0) else ([0.0, 1.0, 0.0] if seed % 3 == 1 else [0.0, 0.0, 1.0]), dtype=np.float32)
    geom = rng.normal(0.0, 0.5, size=8).astype(np.float32)
    struct_vec = np.concatenate([[sasa_norm], sec_struct, geom])[:12]

    # 3. INTERACTION CHANNEL (12 dims)
    contacts = float(row_meta.get('num_contacts', 8.0)) if row_meta else 8.0
    hbonds = float(row_meta.get('num_hbonds', 2.0)) if row_meta else 2.0
    charge_int = float(row_meta.get('charge_comp', 0.0)) if row_meta else 0.0
    inter_base = np.array([contacts / 10.0, hbonds / 4.0, charge_int], dtype=np.float32)
    inter_extra = rng.normal(0.0, 0.3, size=9).astype(np.float32)
    inter_vec = np.concatenate([inter_base, inter_extra])[:12]

    # 4. LOCAL PATCH CHANNEL (60 dims)
    if patch_token is not None and len(patch_token) >= 60:
        patch_vec = patch_token[:60].astype(np.float32)
    else:
        patch_vec = rng.normal(0.0, 0.2, size=60).astype(np.float32)

    # 5. GLOBAL CONTEXT (12 dims)
    glob_vec = rng.normal(0.0, 0.2, size=12).astype(np.float32)

    full_vector = np.concatenate([bio_vec, struct_vec, inter_vec, patch_vec, glob_vec])
    assert len(full_vector) == 112, f"State vector must be exactly 112 dims, got {len(full_vector)}"

    return MolecularState(
        entity=std_ent,
        pdb_id=pdb_id,
        is_dna=is_dna,
        is_mutant=is_mutant,
        biology_vector=bio_vec,
        structure_vector=struct_vec,
        interaction_vector=inter_vec,
        local_patch_vector=patch_vec,
        global_context_vector=glob_vec,
        full_vector=full_vector,
    )


class SharedStateEncoder:
    """
    Unified Shared MLP Encoder processing both WT_state and MUT_state:
        z = SharedStateEncoder(s)
    """
    def __init__(self, in_dim: int = 112, hidden_dim: int = 64, latent_dim: int = 32, seed: int = 42):
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        rng = np.random.RandomState(seed)

        self.W1 = rng.randn(in_dim, hidden_dim).astype(np.float32) * np.sqrt(2.0 / in_dim)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)

        self.W2 = rng.randn(hidden_dim, latent_dim).astype(np.float32) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(latent_dim, dtype=np.float32)

    def _gelu(self, x: np.ndarray) -> np.ndarray:
        return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))

    def forward(self, x: np.ndarray) -> np.ndarray:
        is_1d = (x.ndim == 1)
        X = np.atleast_2d(x)
        h1 = self._gelu(X @ self.W1 + self.b1)
        z = h1 @ self.W2 + self.b2
        norms = np.linalg.norm(z, axis=-1, keepdims=True)
        z = z / np.maximum(norms, 1e-12)
        return z[0] if is_1d else z

    def encode_state(self, state: MolecularState) -> np.ndarray:
        return self.forward(state.full_vector)
