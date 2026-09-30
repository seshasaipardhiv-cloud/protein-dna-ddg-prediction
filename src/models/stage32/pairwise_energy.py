"""
Within-Complex Pairwise Relative-Energy Consistency
===================================================
Constructs and evaluates auxiliary pairwise relative-energy constraints
for mutations originating from the same macromolecular complex.
"""

import numpy as np
from typing import List, Tuple, Dict, Any


def compute_within_complex_pairs(
    complex_ids: np.ndarray,
    observed_ddg: np.ndarray,
    max_pairs_per_complex: int = 50,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extracts within-complex pairs (i, j) and experimental relative target (y_i - y_j).
    """
    rng = np.random.RandomState(seed)
    unique_complexes = np.unique(complex_ids)
    pair_i_list = []
    pair_j_list = []
    rel_targets = []

    for c in unique_complexes:
        idxs = np.where(complex_ids == c)[0]
        if len(idxs) < 2:
            continue
        # Extract pairs
        n_c = len(idxs)
        all_pairs = []
        for i_idx in range(n_c):
            for j_idx in range(i_idx + 1, n_c):
                all_pairs.append((idxs[i_idx], idxs[j_idx]))

        if len(all_pairs) > max_pairs_per_complex:
            chosen_indices = rng.choice(len(all_pairs), size=max_pairs_per_complex, replace=False)
            all_pairs = [all_pairs[k] for k in chosen_indices]

        for idx_i, idx_j in all_pairs:
            pair_i_list.append(idx_i)
            pair_j_list.append(idx_j)
            rel_targets.append(observed_ddg[idx_i] - observed_ddg[idx_j])

    if len(pair_i_list) == 0:
        return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=np.float32)

    return (
        np.array(pair_i_list, dtype=int),
        np.array(pair_j_list, dtype=int),
        np.array(rel_targets, dtype=np.float32),
    )


def compute_pairwise_relative_loss(
    predicted_ddg: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    rel_targets: np.ndarray,
    huber_delta: float = 1.0,
) -> float:
    """
    Computes robust Huber loss over within-complex relative energy predictions:
        pred_rel = predicted_ddg[i] - predicted_ddg[j]
        target_rel = y_i - y_j
    """
    if len(pair_i) == 0:
        return 0.0

    pred_rel = predicted_ddg[pair_i] - predicted_ddg[pair_j]
    diff = np.abs(pred_rel - rel_targets)
    # Robust Huber loss
    huber = np.where(diff <= huber_delta, 0.5 * (diff ** 2), huber_delta * (diff - 0.5 * huber_delta))
    return float(np.mean(huber))
