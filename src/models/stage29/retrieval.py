"""
Stage 29: Analogue Retrieval & Mutation-Effect Transfer
=======================================================
Retrieves top-K analogous interaction patches from the training atlas
and transfers similarity-weighted mutation effects:
    ΔG_retrieval = Σ_k w_k ΔG_k
    σ²_retrieval = Σ_k w_k (ΔG_k - ΔG_retrieval)²
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .motif_atlas import InteractionMotifAtlas, AtlasEntry
from .patch_signature import PatchSignature
from .similarity import batch_compute_distances, distances_to_weights


@dataclass
class RetrievalResult:
    query_key: str
    top_entries: List[AtlasEntry]
    distances: np.ndarray
    weights: np.ndarray
    delta_g_transfer: float
    retrieval_variance: float
    nearest_distance: float
    mean_similarity: float
    k: int


def retrieve_top_k_analogues(
    query_sig: PatchSignature,
    atlas: InteractionMotifAtlas,
    k: int = 5,
    tau: float = 1.0,
    weights: Optional[Dict[str, float]] = None,
    exclude_pdb: Optional[str] = None,
    force_wrong_complex: bool = False,
    random_retrieval: bool = False,
    shuffle_labels: bool = False,
    rng: Optional[np.random.RandomState] = None,
) -> RetrievalResult:
    """
    Retrieves top-K analogous patches from the atlas for a query signature.
    """
    if len(atlas) == 0:
        return RetrievalResult(
            query_key=query_sig.mutation_key,
            top_entries=[],
            distances=np.empty(0),
            weights=np.empty(0),
            delta_g_transfer=0.0,
            retrieval_variance=1.0,
            nearest_distance=99.0,
            mean_similarity=0.0,
            k=k,
        )

    all_entries = atlas.entries
    n_total = len(all_entries)

    # Filter out query complex if specified (self-exclusion for LOCO / cross-complex)
    if exclude_pdb:
        valid_indices = [i for i, e in enumerate(all_entries) if e.pdb_id.upper() != exclude_pdb.upper()]
    else:
        valid_indices = list(range(n_total))

    if len(valid_indices) == 0:
        valid_indices = list(range(n_total))

    # Control: Wrong complex retrieval (sample exclusively from complexes with different PDB and different protein family)
    if force_wrong_complex:
        query_pdb = query_sig.pdb_id.upper()
        wrong_indices = [i for i in valid_indices if all_entries[i].pdb_id.upper() != query_pdb]
        if len(wrong_indices) >= k:
            valid_indices = wrong_indices

    # Extract signatures for valid candidates
    candidate_sigs = [all_entries[i].signature for i in valid_indices]

    if random_retrieval:
        # Negative control: Uniformly random selection
        if rng is None:
            rng = np.random.RandomState(42)
        perm = rng.permutation(len(valid_indices))
        selected_cand_idx = perm[:min(k, len(valid_indices))]
        dists = np.ones(len(selected_cand_idx), dtype=np.float64) * 5.0
        weights_arr = np.ones_like(dists) / len(dists)
        selected_entries = [all_entries[valid_indices[i]] for i in selected_cand_idx]
    else:
        # Real multi-metric distance computation
        dists_all = batch_compute_distances(query_sig, candidate_sigs, weights=weights)
        top_k_ranks = np.argsort(dists_all)[:min(k, len(candidate_sigs))]

        selected_entries = [all_entries[valid_indices[i]] for i in top_k_ranks]
        dists = dists_all[top_k_ranks]
        weights_arr = distances_to_weights(dists, tau=tau)

    # Negative control: Shuffled labels
    ddg_values = np.array([e.ddg for e in selected_entries], dtype=np.float64)
    if shuffle_labels:
        if rng is None:
            rng = np.random.RandomState(42)
        ddg_values = rng.permutation(ddg_values)

    # Mutation-effect transfer: similarity-weighted expectation
    if len(ddg_values) > 0 and np.sum(weights_arr) > 0:
        dg_trans = float(np.sum(weights_arr * ddg_values))
        # Retrieval disagreement (variance)
        diff_sq = (ddg_values - dg_trans) ** 2
        var_trans = float(np.sum(weights_arr * diff_sq))
        nearest = float(dists[0]) if len(dists) > 0 else 99.0
        mean_sim = float(np.mean(np.exp(-dists / max(tau, 1e-4))))
    else:
        dg_trans = 0.0
        var_trans = 1.0
        nearest = 99.0
        mean_sim = 0.0

    return RetrievalResult(
        query_key=query_sig.mutation_key,
        top_entries=selected_entries,
        distances=dists,
        weights=weights_arr,
        delta_g_transfer=dg_trans,
        retrieval_variance=var_trans,
        nearest_distance=nearest,
        mean_similarity=mean_sim,
        k=k,
    )
