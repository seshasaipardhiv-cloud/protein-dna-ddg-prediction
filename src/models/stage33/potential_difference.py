"""
Stage 33: Potential Differencing & Thermodynamic Symmetries
===========================================================
Computes DeltaPhi = Phi(WT) - Phi(MUT) and verifies:
1. Exact gauge invariance: (Phi + c) leaves DeltaPhi unchanged
2. Exact physical sign antisymmetry: DeltaPhi(MUT -> WT) = - DeltaPhi(WT -> MUT)
"""

import numpy as np
from typing import Union


def compute_potential_difference(
    phi_wt: Union[float, np.ndarray],
    phi_mut: Union[float, np.ndarray],
) -> Union[float, np.ndarray]:
    """
    Project sign convention: DeltaDelta G = Delta G_WT - Delta G_MUT
    Therefore: DeltaPhi = Phi_WT - Phi_MUT
    """
    return phi_wt - phi_mut


def verify_gauge_invariance(
    phi_wt: float,
    phi_mut: float,
    shift: float = 42.12345,
    atol: float = 1e-11,
) -> bool:
    """
    Verifies gauge invariance:
        [Phi(WT) + c] - [Phi(MUT) + c] == Phi(WT) - Phi(MUT)
    """
    diff_orig = compute_potential_difference(phi_wt, phi_mut)
    diff_shifted = compute_potential_difference(phi_wt + shift, phi_mut + shift)
    return bool(abs(diff_orig - diff_shifted) < atol)


def verify_reverse_mutation_symmetry(
    phi_wt: float,
    phi_mut: float,
    atol: float = 1e-12,
) -> bool:
    """
    Verifies reverse mutation antisymmetry:
        DeltaPhi(WT -> MUT) + DeltaPhi(MUT -> WT) == 0
    """
    fwd = compute_potential_difference(phi_wt, phi_mut)
    rev = compute_potential_difference(phi_mut, phi_wt)
    return bool(abs(fwd + rev) < atol)
