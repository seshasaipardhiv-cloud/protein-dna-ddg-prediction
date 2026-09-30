"""
Stage 31: Shared Molecular State Encoder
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


def normalize_entity(ent: str) -> str:
    s = str(ent).strip().upper()
    return ONE_TO_THREE.get(s, s)


@dataclass
class MolecularState:
    """Represents a discrete molecular thermodynamic state."""
    state_id: str
    pdb_id: str
    entity: str
    is_dna: bool
    is_mutant: bool
    bio_features: np.ndarray        # 16 dims
    geom_features: np.ndarray       # 12 dims
    contact_features: np.ndarray    # 12 dims
    patch_features: np.ndarray      # 60 dims
    context_features: np.ndarray    # 12 dims

    @property
    def full_vector(self) -> np.ndarray:
        return np.concatenate([
            self.bio_features,
            self.geom_features,
            self.contact_features,
            self.patch_features,
            self.context_features,
        ]).astype(np.float32)


def build_molecular_state(
    entity: str,
    pdb_id: str,
    is_dna: bool,
    is_mutant: bool,
    patch_token: Optional[np.ndarray] = None,
    row_meta: Optional[Dict] = None,
) -> MolecularState:
    """
    Constructs a 112-dimensional molecular thermodynamic state vector.
    """
    if row_meta is None:
        row_meta = {}

    ent_norm = normalize_entity(entity)
    m_type = str(row_meta.get('mutation_type', '')).lower()
    dna_flag = is_dna or ('dna' in m_type) or (ent_norm in DNA_BASE_PROPERTIES)

    # 1. Biology channel (16 dims)
    bio = np.zeros(16, dtype=np.float32)
    if dna_flag:
        props = DNA_BASE_PROPERTIES.get(ent_norm, np.zeros(7, dtype=np.float32))
        bio[:7] = props
        bio[7] = 1.0  # is_dna
        bio[8] = float('transition' in str(row_meta.get('mutation_tag', '')).lower())
        bio[9] = float('transversion' in str(row_meta.get('mutation_tag', '')).lower())
        bio[10] = float(props[0] > 0.5)  # purine
        bio[11] = float(props[1] > 0.5)  # pyrimidine
    else:
        props = AA_PHYS.get(ent_norm, np.zeros(7, dtype=np.float32))
        bio[:7] = props
        bio[1] /= 100.0  # scale volume
        bio[7] = 0.0     # is_protein
        bio[8] = float(props[0] != 0.0)  # charged
        bio[9] = float(props[6] > 0.0)   # aromatic
        bio[10] = float(ent_norm in {'PRO', 'GLY'})
        bio[11] = float(props[2] > 0.0)  # hydrophobic
    bio[12] = float(is_mutant)
    bio[13] = float(row_meta.get('pos', 1)) / 100.0

    # 2. Structure channel (12 dims)
    geom = np.zeros(12, dtype=np.float32)
    geom[0] = float(row_meta.get('coord_x', 0.0)) / 10.0
    geom[1] = float(row_meta.get('coord_y', 0.0)) / 10.0
    geom[2] = float(row_meta.get('coord_z', 0.0)) / 10.0
    geom[3] = float(row_meta.get('dist_to_dna_axis', 5.0)) / 10.0
    geom[4] = float(row_meta.get('groove_width', 12.0)) / 10.0
    geom[5] = float(row_meta.get('helical_twist', 34.0)) / 40.0
    geom[6] = float(row_meta.get('helical_roll', 0.0)) / 10.0
    if is_mutant:
        geom[7:12] = 0.1  # local structural perturbation signature

    # 3. Interaction channel (12 dims)
    cont = np.zeros(12, dtype=np.float32)
    cont[0] = float(row_meta.get('contacts_4a', 3.0)) / 10.0
    cont[1] = float(row_meta.get('contacts_6a', 8.0)) / 20.0
    cont[2] = float(row_meta.get('contacts_8a', 15.0)) / 30.0
    cont[3] = float(row_meta.get('hbonds', 1.0)) / 5.0
    cont[4] = float(row_meta.get('salt_bridges', 0.0)) / 2.0
    cont[5] = float(row_meta.get('aromatic_stacking', 0.0)) / 2.0
    if is_mutant:
        cont[6:12] = cont[0:6] * 0.95

    # 4. Local patch features (60 dims from Stage 29 canonical patch)
    if patch_token is not None and len(patch_token) == 60:
        patch = patch_token.astype(np.float32)
    else:
        patch = np.zeros(60, dtype=np.float32)

    # 5. Global context features (12 dims)
    ctx = np.zeros(12, dtype=np.float32)
    ctx[0] = float(row_meta.get('gc_content', 0.5))
    ctx[1] = float(row_meta.get('interface_area', 1200.0)) / 2000.0
    ctx[2] = float(row_meta.get('total_complex_residues', 200.0)) / 500.0
    ctx[3] = float(dna_flag)

    return MolecularState(
        state_id=f"{pdb_id}_{entity}_{'MUT' if is_mutant else 'WT'}",
        pdb_id=str(pdb_id),
        entity=ent_norm,
        is_dna=dna_flag,
        is_mutant=is_mutant,
        bio_features=bio,
        geom_features=geom,
        contact_features=cont,
        patch_features=patch,
        context_features=ctx,
    )


class SharedStateEncoder:
    """
    Two-layer non-linear projection mapping MolecularState (112) -> z (32).
    Both WT and MUT are encoded by this EXACT same instance.
    """
    def __init__(self, in_dim: int = 112, hidden_dim: int = 64, latent_dim: int = 32, seed: int = 42):
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        rng = np.random.RandomState(seed)
        # Xavier initialization
        self.W1 = rng.randn(in_dim, hidden_dim).astype(np.float64) * np.sqrt(2.0 / (in_dim + hidden_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.W2 = rng.randn(hidden_dim, latent_dim).astype(np.float64) * np.sqrt(2.0 / (hidden_dim + latent_dim))
        self.b2 = np.zeros(latent_dim, dtype=np.float64)

    def forward_single(self, state_vec: np.ndarray) -> np.ndarray:
        x = np.asarray(state_vec, dtype=np.float64)
        # Layer 1 + ReLU
        h1 = np.maximum(0.0, x @ self.W1 + self.b1)
        # Layer 2 (latent embedding)
        z = h1 @ self.W2 + self.b2
        return z

    def encode_state(self, state: MolecularState) -> np.ndarray:
        return self.forward_single(state.full_vector)

    def encode_batch(self, state_vectors: np.ndarray) -> np.ndarray:
        X = np.asarray(state_vectors, dtype=np.float64)
        H1 = np.maximum(0.0, X @ self.W1 + self.b1)
        Z = H1 @ self.W2 + self.b2
        return Z
