"""
Stage 30: Transformation Similarity & Directional Matching Engine
==================================================================
Computes multi-level transformation distance:
    D_transform = λ1 D_chem + λ2 D_contact + λ3 D_geom + λ4 D_shape

Includes:
    - Directional alignment score: cos(T_query, T_atlas)
    - Chemistry-first matching constraint
    - Vectorized batch distance computation
"""

from typing import Dict, List, Optional, Tuple
import numpy as np

from .transformation import MutationTransformation


def compute_transformation_distances(
    q_trans: MutationTransformation,
    atlas_trans_list: List[MutationTransformation],
    weights: Optional[Dict[str, float]] = None,
    enforce_chemistry_match: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes (distances, directional_alignments) from a query transformation
    to a list of atlas transformations.
    """
    n = len(atlas_trans_list)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    if weights is None:
        weights = {
            'chem': 0.35,
            'contact': 0.25,
            'geom': 0.20,
            'shape': 0.20,
        }

    # Stack full vectors: (N, 52)
    a_tokens = np.stack([t.t_full for t in atlas_trans_list], axis=0)  # (N, 52)
    q_token = q_trans.t_full.reshape(1, 52)

    # Level slices:
    # 0..16: chem
    # 16..28: geom
    # 28..40: contact
    # 40..52: shape

    d_chem = np.linalg.norm(a_tokens[:, 0:16] - q_token[:, 0:16], axis=1)
    d_geom = np.linalg.norm(a_tokens[:, 16:28] - q_token[:, 16:28], axis=1)
    d_contact = np.linalg.norm(a_tokens[:, 28:40] - q_token[:, 28:40], axis=1)
    d_shape = np.linalg.norm(a_tokens[:, 40:52] - q_token[:, 40:52], axis=1)

    total_dist = (
        weights.get('chem', 0.35) * d_chem +
        weights.get('contact', 0.25) * d_contact +
        weights.get('geom', 0.20) * d_geom +
        weights.get('shape', 0.20) * d_shape
    )

    # Directional alignment cosine: dot(q, a) / (||q|| * ||a||)
    q_norm = np.linalg.norm(q_token) + 1e-9
    a_norms = np.linalg.norm(a_tokens, axis=1) + 1e-9
    dots = np.sum(a_tokens * q_token, axis=1)
    dir_alignment = dots / (q_norm * a_norms)  # range [-1, 1]

    # Chemistry-first penalty: heavily penalize mismatched chemical mutation classes
    if enforce_chemistry_match:
        for i, a_t in enumerate(atlas_trans_list):
            if a_t.mutation_class != q_trans.mutation_class:
                total_dist[i] += 5.0

    return total_dist, dir_alignment
