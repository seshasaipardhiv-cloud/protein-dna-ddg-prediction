"""
Stage 31: Thermodynamic Cycle Consistency & Path Closure
========================================================
Quantifies and tests path consistency in the latent thermodynamic landscape:
    Cycle closure: ∮ dΦ = ΔΦ(A->B) + ΔΦ(B->C) + ΔΦ(C->A) = 0

Key Mathematical Property:
    Under a scalar state potential formulation, cycle closure is identically ZERO:
    (Φ_A - Φ_B) + (Φ_B - Φ_C) + (Φ_C - Φ_A) ≡ 0.

Diagnostics:
1. Virtual cycle test: Evaluates virtual loops WT -> M_i -> M_j -> WT.
2. Path inconsistency: Compares direct predicted difference vs composite path difference.
"""

from typing import Dict, List, Tuple
import numpy as np


def compute_cycle_closure_error(
    phi_a: float,
    phi_b: float,
    phi_c: float,
) -> float:
    """
    Computes loop closure: ΔΦ(A->B) + ΔΦ(B->C) + ΔΦ(C->A).
    Must evaluate to 0.0 within numerical precision.
    """
    delta_ab = phi_a - phi_b
    delta_bc = phi_b - phi_c
    delta_ca = phi_c - phi_a
    return float(delta_ab + delta_bc + delta_ca)


def evaluate_virtual_cycles(
    phi_wt: float,
    phi_mut_list: List[float],
) -> Dict[str, float]:
    """
    Evaluates virtual triangular loops: WT -> M_i -> M_j -> WT across all mutant pairs.
    """
    n = len(phi_mut_list)
    if n < 2:
        return {
            'n_cycles': 0,
            'mean_closure_error': 0.0,
            'max_closure_error': 0.0,
            'is_conservative_field': True,
        }

    errors = []
    for i in range(n):
        for j in range(i + 1, min(n, i + 10)):
            phi_mi = phi_mut_list[i]
            phi_mj = phi_mut_list[j]
            err = compute_cycle_closure_error(phi_wt, phi_mi, phi_mj)
            errors.append(abs(err))

    mean_err = float(np.mean(errors)) if len(errors) > 0 else 0.0
    max_err = float(np.max(errors)) if len(errors) > 0 else 0.0

    return {
        'n_cycles': len(errors),
        'mean_closure_error': mean_err,
        'max_closure_error': max_err,
        'is_conservative_field': bool(max_err < 1e-10),
    }


def compute_path_inconsistency(
    pred_direct: float,
    pred_intermediates: List[float],
) -> float:
    """
    Compares direct predicted ΔΔG vs sum of intermediate transitions:
        |ΔΔG_direct - Σ ΔΔG_intermediates|
    """
    composite = sum(pred_intermediates)
    return float(abs(pred_direct - composite))
