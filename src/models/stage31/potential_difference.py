"""
Stage 31: Potential Difference & Gauge Invariance Engine
========================================================
Computes directional binding free-energy changes as differences of state potentials:
    ΔΔG_project = Φ(WT, C) - Φ(MUT, C)

Key Invariants:
1. Sign Convention: ΔΔG = ΔG_WT - ΔG_MUT
2. Gauge Invariance: Φ(state) + c produces identical ΔΦ for any scalar constant c.
3. Antisymmetry: ΔΦ(MUT -> WT) = -ΔΦ(WT -> MUT)
"""

from typing import Dict, Tuple
import numpy as np


def compute_potential_difference(
    phi_wt: float,
    phi_mut: float,
) -> float:
    """
    Computes directional potential difference ΔΦ = Φ_WT - Φ_MUT.
    """
    return float(phi_wt - phi_mut)


def compute_potential_difference_batch(
    phi_wt_arr: np.ndarray,
    phi_mut_arr: np.ndarray,
) -> np.ndarray:
    """
    Computes batch potential differences: ΔΦ = Φ_WT - Φ_MUT.
    """
    return (np.asarray(phi_wt_arr, dtype=np.float64) - np.asarray(phi_mut_arr, dtype=np.float64))


def verify_gauge_invariance(
    phi_wt: float,
    phi_mut: float,
    c: float = 42.0,
    tol: float = 1e-12,
) -> bool:
    """
    Verifies that shifting both potentials by an arbitrary constant c
    leaves the potential difference unchanged.
    """
    delta_orig = compute_potential_difference(phi_wt, phi_mut)
    delta_shifted = compute_potential_difference(phi_wt + c, phi_mut + c)
    return bool(abs(delta_orig - delta_shifted) < tol)


def verify_reverse_mutation_symmetry(
    phi_wt: float,
    phi_mut: float,
    tol: float = 1e-12,
) -> bool:
    """
    Verifies that reversing the mutation yields exact negative potential difference:
        ΔΦ(MUT -> WT) = -ΔΦ(WT -> MUT)
    """
    delta_fwd = compute_potential_difference(phi_wt, phi_mut)
    delta_rev = compute_potential_difference(phi_mut, phi_wt)
    return bool(abs(delta_fwd + delta_rev) < tol)
