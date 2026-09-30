"""
Stage 31: Within-Complex Pairwise Relative Energy Constraint
=============================================================
Enforces thermodynamic consistency between mutants of the same complex:
    ΔΔG_i = Φ(WT) - Φ(M_i)
    ΔΔG_j = Φ(WT) - Φ(M_j)
Subtracting yields:
    Φ(M_i) - Φ(M_j) = ΔΔG_j - ΔΔG_i

Auxiliary Loss:
    L_pair = (1 / |Pairs|) Σ w_ij [ (Φ(M_i) - Φ(M_j)) - (ΔΔG_j - ΔΔG_i) ]²

Thermodynamic Margin:
    Sign of potential difference Φ(M_i) - Φ(M_j) must match sign of ΔΔG_j - ΔΔG_i.
"""

from typing import Dict, List, Tuple, Optional
import numpy as np


def compute_within_complex_pairs(
    complex_mutant_indices: List[int],
    ddg_values: np.ndarray,
    max_pairs_per_complex: int = 50,
    rng: Optional[np.random.RandomState] = None,
) -> List[Tuple[int, int, float]]:
    """
    Constructs pairwise mutant pairs (i, j) from the same complex.
    Target relative difference: rel_target = ddg_j - ddg_i.
    """
    n = len(complex_mutant_indices)
    if n < 2:
        return []

    if rng is None:
        rng = np.random.RandomState(42)

    pairs = []
    # All pairs if small, sampled if large
    if n * (n - 1) // 2 <= max_pairs_per_complex:
        for a in range(n):
            for b in range(a + 1, n):
                idx_i = complex_mutant_indices[a]
                idx_j = complex_mutant_indices[b]
                rel_target = float(ddg_values[idx_j] - ddg_values[idx_i])
                pairs.append((idx_i, idx_j, rel_target))
    else:
        sampled = set()
        while len(pairs) < max_pairs_per_complex and len(sampled) < n * (n - 1):
            a, b = rng.choice(n, size=2, replace=False)
            pair_key = (min(a, b), max(a, b))
            if pair_key in sampled:
                continue
            sampled.add(pair_key)
            idx_i = complex_mutant_indices[a]
            idx_j = complex_mutant_indices[b]
            rel_target = float(ddg_values[idx_j] - ddg_values[idx_i])
            pairs.append((idx_i, idx_j, rel_target))

    return pairs


def compute_pairwise_relative_loss(
    phi_mut_arr: np.ndarray,
    pairs: List[Tuple[int, int, float]],
    weights: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Computes pairwise relative energy MSE loss and ranking concordance.
    Returns:
        (loss_pair, concordance_rate)
    """
    if len(pairs) == 0:
        return 0.0, 1.0

    phi_m = np.asarray(phi_mut_arr, dtype=np.float64)
    diffs = []
    concordant = 0
    total_non_zero = 0

    for idx, (i, j, rel_target) in enumerate(pairs):
        pred_diff = phi_m[i] - phi_m[j]  # Predicted Φ(M_i) - Φ(M_j)
        err = pred_diff - rel_target
        w = weights[idx] if weights is not None else 1.0
        diffs.append(w * (err ** 2))

        # Check ranking concordance
        if abs(rel_target) > 1e-4:
            total_non_zero += 1
            if np.sign(pred_diff) == np.sign(rel_target):
                concordant += 1

    loss = float(np.mean(diffs))
    concordance = float(concordant / total_non_zero) if total_non_zero > 0 else 1.0
    return loss, concordance
