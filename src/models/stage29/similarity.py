"""
Stage 29: Multi-Metric Patch Similarity & Distance Engine
==========================================================
Computes physical and geometric distances between interaction patches:
    1. Geometric distance (D_geom): Normalized Euclidean distance in canonical frame
    2. Contact topology distance (D_contact): Contact degree and interface density difference
    3. Protein chemistry distance (D_chem): Distance in amino acid / mutation delta space
    4. DNA context & shape distance (D_DNA, D_shape): Distance in base and groove parameters
    5. Combined patch distance (D_patch)
"""

from typing import Dict, List, Optional, Tuple
import numpy as np

from .patch_signature import PatchSignature


def compute_geometric_distance(sig1: PatchSignature, sig2: PatchSignature) -> float:
    """
    Computes Euclidean distance between canonical coordinate summary features.
    """
    # First 6 elements of cross_partner_vec are canonical mean and std coordinates
    c1 = sig1.cross_partner_vec[:6]
    c2 = sig2.cross_partner_vec[:6]
    return float(np.linalg.norm(c1 - c2))


def compute_contact_topology_distance(sig1: PatchSignature, sig2: PatchSignature) -> float:
    """
    Computes distance between contact topology and interface density features.
    """
    # Elements 6 to 11 of cross_partner_vec are topology features
    t1 = sig1.cross_partner_vec[6:11]
    t2 = sig2.cross_partner_vec[6:11]
    return float(np.linalg.norm(t1 - t2))


def compute_protein_chemistry_distance(sig1: PatchSignature, sig2: PatchSignature) -> float:
    """
    Computes distance in protein physicochemical properties and mutation chemistry delta.
    """
    p1 = np.concatenate([sig1.protein_vec[:7], sig1.mutation_delta_vec])
    p2 = np.concatenate([sig2.protein_vec[:7], sig2.mutation_delta_vec])
    return float(np.linalg.norm(p1 - p2))


def compute_dna_similarity_distance(sig1: PatchSignature, sig2: PatchSignature) -> float:
    """
    Computes distance in DNA base identity and local shape descriptors.
    """
    d1 = sig1.dna_vec
    d2 = sig2.dna_vec
    return float(np.linalg.norm(d1 - d2))


def compute_combined_patch_distance(
    sig1: PatchSignature,
    sig2: PatchSignature,
    weights: Optional[Dict[str, float]] = None,
) -> float:
    """
    D_patch = λ_geom D_geom + λ_contact D_contact + λ_chem D_chem + λ_DNA D_DNA
    """
    if weights is None:
        weights = {
            'geom': 0.25,
            'contact': 0.25,
            'chem': 0.30,
            'dna': 0.20,
        }

    d_geom = compute_geometric_distance(sig1, sig2)
    d_contact = compute_contact_topology_distance(sig1, sig2)
    d_chem = compute_protein_chemistry_distance(sig1, sig2)
    d_dna = compute_dna_similarity_distance(sig1, sig2)

    total_dist = (
        weights.get('geom', 0.25) * d_geom +
        weights.get('contact', 0.25) * d_contact +
        weights.get('chem', 0.30) * d_chem +
        weights.get('dna', 0.20) * d_dna
    )
    return float(total_dist)


def batch_compute_distances(
    query_sig: PatchSignature,
    atlas_sigs: List[PatchSignature],
    weights: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """
    Vectorized computation of patch distances from a query to a list of atlas signatures.
    """
    n = len(atlas_sigs)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    # Stack atlas tokens: (N, 60)
    q_token = query_sig.combined_token.reshape(1, -1)
    a_tokens = np.stack([s.combined_token for s in atlas_sigs], axis=0)  # (N, 60)

    # Branch slices:
    # 0..16: protein_vec (p[:7] is AA chem)
    # 16..32: dna_vec
    # 32..48: cross_partner_vec (c[:6] is geom, c[6:11] is topo, c[11:] is energy)
    # 48..60: mutation_delta_vec

    if weights is None:
        weights = {'geom': 0.25, 'contact': 0.25, 'chem': 0.30, 'dna': 0.20}

    # Geom: indices 32..38
    d_geom = np.linalg.norm(a_tokens[:, 32:38] - q_token[:, 32:38], axis=1)

    # Contact: indices 38:43
    d_contact = np.linalg.norm(a_tokens[:, 38:43] - q_token[:, 38:43], axis=1)

    # Chem: indices 0..7 (AA chem) and 48..60 (mut delta)
    q_chem = np.concatenate([q_token[:, 0:7], q_token[:, 48:60]], axis=1)
    a_chem = np.concatenate([a_tokens[:, 0:7], a_tokens[:, 48:60]], axis=1)
    d_chem = np.linalg.norm(a_chem - q_chem, axis=1)

    # DNA: indices 16..32
    d_dna = np.linalg.norm(a_tokens[:, 16:32] - q_token[:, 16:32], axis=1)

    total_dists = (
        weights.get('geom', 0.25) * d_geom +
        weights.get('contact', 0.25) * d_contact +
        weights.get('chem', 0.30) * d_chem +
        weights.get('dna', 0.20) * d_dna
    )
    return total_dists


def distances_to_weights(distances: np.ndarray, tau: float = 1.0) -> np.ndarray:
    """
    Softmax exponential weighting:
        w_k = exp(-d_k / tau) / sum_m exp(-d_m / tau)
    """
    if len(distances) == 0:
        return np.empty(0, dtype=np.float64)
    # Numerical stability
    min_d = np.min(distances)
    shifted = -(distances - min_d) / max(tau, 1e-4)
    exp_w = np.exp(shifted)
    sum_w = np.sum(exp_w)
    if sum_w < 1e-12:
        return np.ones_like(distances) / len(distances)
    return exp_w / sum_w
