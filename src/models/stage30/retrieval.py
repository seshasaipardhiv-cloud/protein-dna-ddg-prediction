"""
Stage 30: Directional Transformation Retrieval & Robust Aggregation
====================================================================
Retrieves top-K analogous mutation transformations from the atlas
and transfers Stage 26 residual corrections:
    r_hat = RobustAggregate({r_k, w_k})

Weighting includes:
    w_k ∝ exp(-D_transform_k / tau) * Q_transport_k * max(0, DirMatch_k)

Aggregation Modes:
    1. Weighted Median (default, robust against outliers)
    2. Weighted Mean
    3. Huber / Trimmed Mean
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .residual_atlas import MutationTransformationAtlas, ResidualAtlasEntry
from .transformation import MutationTransformation
from .transformation_similarity import compute_transformation_distances
from .transport import compute_transport_quality


@dataclass
class TransformationRetrievalResult:
    query_key: str
    top_entries: List[ResidualAtlasEntry]
    distances: np.ndarray
    weights: np.ndarray
    transferred_residual: float
    retrieval_variance: float
    nearest_distance: float
    transport_qualities: np.ndarray
    directional_alignments: np.ndarray
    k: int


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """
    Computes weighted median of 1D values with normalized weights.
    """
    if len(values) == 0:
        return 0.0
    if len(values) == 1:
        return float(values[0])

    sort_idx = np.argsort(values)
    v_sorted = values[sort_idx]
    w_sorted = weights[sort_idx]

    cum_w = np.cumsum(w_sorted)
    cutoff = 0.5 * cum_w[-1]
    idx = np.searchsorted(cum_w, cutoff)
    idx = min(idx, len(v_sorted) - 1)
    return float(v_sorted[idx])


def retrieve_transformation_analogues(
    query_trans: MutationTransformation,
    atlas: MutationTransformationAtlas,
    query_key: str = "QUERY",
    query_pdb: Optional[str] = None,
    k: int = 5,
    tau: float = 2.0,
    aggregation_mode: str = "weighted_median",
    weights_metric: Optional[Dict[str, float]] = None,
    enforce_chemistry_match: bool = False,
    force_wrong_complex: bool = False,
    random_retrieval: bool = False,
    shuffle_residuals: bool = False,
    shuffle_direction: bool = False,
    rng: Optional[np.random.RandomState] = None,
) -> TransformationRetrievalResult:
    """
    Retrieves top-K analogous transformations and transfers residual corrections.
    """
    if len(atlas) == 0:
        return TransformationRetrievalResult(
            query_key=query_key,
            top_entries=[],
            distances=np.empty(0),
            weights=np.empty(0),
            transferred_residual=0.0,
            retrieval_variance=1.0,
            nearest_distance=99.0,
            transport_qualities=np.empty(0),
            directional_alignments=np.empty(0),
            k=k,
        )

    all_entries = atlas.entries
    n_total = len(all_entries)

    # Exclude query complex if provided
    if query_pdb:
        valid_indices = [i for i, e in enumerate(all_entries) if e.pdb_id.upper() != query_pdb.upper()]
    else:
        valid_indices = list(range(n_total))

    if len(valid_indices) == 0:
        valid_indices = list(range(n_total))

    # Control: Wrong complex retrieval
    if force_wrong_complex and query_pdb:
        wrong_indices = [i for i in valid_indices if all_entries[i].pdb_id.upper() != query_pdb.upper()]
        if len(wrong_indices) >= k:
            valid_indices = wrong_indices

    candidate_entries = [all_entries[i] for i in valid_indices]
    candidate_trans = [e.patch_record.transformation for e in candidate_entries]

    if random_retrieval:
        if rng is None:
            rng = np.random.RandomState(42)
        perm = rng.permutation(len(candidate_entries))
        top_indices = perm[:min(k, len(candidate_entries))]
        top_entries = [candidate_entries[i] for i in top_indices]
        dists = np.ones(len(top_entries), dtype=np.float64) * 5.0
        dir_aligns = np.ones(len(top_entries), dtype=np.float64)
        transport_q = np.ones(len(top_entries), dtype=np.float64)
    else:
        # Compute multi-level transformation distances and directional cosine alignments
        dists_all, dir_aligns_all = compute_transformation_distances(
            query_trans,
            candidate_trans,
            weights=weights_metric,
            enforce_chemistry_match=enforce_chemistry_match,
        )
        top_indices = np.argsort(dists_all)[:min(k, len(candidate_entries))]
        top_entries = [candidate_entries[i] for i in top_indices]
        dists = dists_all[top_indices]
        dir_aligns = dir_aligns_all[top_indices]

        # Compute counterfactual transport quality for top-K
        transport_q = np.array([
            compute_transport_quality(query_trans, candidate_trans[i])
            for i in top_indices
        ], dtype=np.float64)

    # Direction shuffle negative control
    if shuffle_direction:
        dir_aligns = -dir_aligns

    # Extract Stage 26 OOF residuals
    residuals = np.array([e.stage26_residual for e in top_entries], dtype=np.float64)

    # Shuffled residuals negative control
    if shuffle_residuals:
        if rng is None:
            rng = np.random.RandomState(42)
        residuals = rng.permutation(residuals)

    # Compute composite transfer weights:
    # w_k ∝ exp(-d_k / tau) * Q_transport * max(0.1, dir_align)
    min_d = np.min(dists) if len(dists) > 0 else 0.0
    exp_sim = np.exp(-(dists - min_d) / max(tau, 1e-4))
    dir_factors = np.clip(dir_aligns, 0.05, 1.0)
    raw_weights = exp_sim * transport_q * dir_factors

    sum_w = np.sum(raw_weights)
    if sum_w < 1e-12 or len(raw_weights) == 0:
        weights = np.ones_like(residuals) / max(len(residuals), 1)
    else:
        weights = raw_weights / sum_w

    # Aggregate transferred residual
    if aggregation_mode == "weighted_mean":
        r_hat = float(np.sum(weights * residuals))
    elif aggregation_mode == "weighted_median":
        r_hat = weighted_median(residuals, weights)
    else:
        # Default weighted median
        r_hat = weighted_median(residuals, weights)

    # Retrieval disagreement variance
    diff_sq = (residuals - r_hat) ** 2
    var_res = float(np.sum(weights * diff_sq)) if len(residuals) > 0 else 1.0
    nearest_d = float(dists[0]) if len(dists) > 0 else 99.0

    return TransformationRetrievalResult(
        query_key=query_key,
        top_entries=top_entries,
        distances=dists,
        weights=weights,
        transferred_residual=r_hat,
        retrieval_variance=var_res,
        nearest_distance=nearest_d,
        transport_qualities=transport_q,
        directional_alignments=dir_aligns,
        k=len(top_entries),
    )
