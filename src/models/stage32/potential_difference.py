"""
Bound State Potential Difference & Thermodynamic Symmetries
============================================================
Computes DeltaPhi_bound = Phi_bound(WT) - Phi_bound(MUT) and verifies:
1. Exact gauge invariance: (Phi + c) leaves DeltaPhi identical
2. Exact physical sign antisymmetry: DeltaPhi(MUT -> WT) = - DeltaPhi(WT -> MUT)
"""

import numpy as np
from typing import Tuple, Union


def compute_bound_potential_difference(
    phi_wt: Union[float, np.ndarray],
    phi_mut: Union[float, np.ndarray],
) -> Union[float, np.ndarray]:
    """
    Computes thermodynamic bound state potential difference.
    Sign convention: DeltaPhi = Phi_WT - Phi_MUT
    """
    return phi_wt - phi_mut


def verify_bound_gauge_invariance(
    phi_wt: float,
    phi_mut: float,
    shift: float = 42.12345,
    atol: float = 1e-12,
) -> bool:
    """
    Verifies that adding an arbitrary constant c to the potential field
    leaves the potential difference DeltaPhi strictly unchanged.
    """
    diff_orig = compute_bound_potential_difference(phi_wt, phi_mut)
    diff_shifted = compute_bound_potential_difference(phi_wt + shift, phi_mut + shift)
    return bool(abs(diff_orig - diff_shifted) < atol)


def verify_bound_reverse_symmetry(
    phi_wt: float,
    phi_mut: float,
    atol: float = 1e-12,
) -> bool:
    """
    Verifies physical sign antisymmetry:
    DeltaPhi(WT -> MUT) + DeltaPhi(MUT -> WT) == 0
    """
    fwd = compute_bound_potential_difference(phi_wt, phi_mut)
    rev = compute_bound_potential_difference(phi_mut, phi_wt)
    return bool(abs(fwd + rev) < atol)
