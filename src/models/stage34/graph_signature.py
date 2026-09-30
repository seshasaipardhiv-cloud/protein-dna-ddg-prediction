"""
Stage 34: Graph-Based Environmental Signatures (mCSM Style)
===========================================================
Extracts compact interpretable classical graph signature representations
across distance shells (5 Å, 10 Å, 15 Å, 20 Å) inspired by mCSM / mmCSM-NA.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd


def extract_shell_signature(
    z_5A: np.ndarray,
    z_10A: np.ndarray,
    z_15A: np.ndarray,
    z_20A: np.ndarray,
) -> Dict[str, float]:
    """
    Computes compact summary features from multiscale distance shell representations.
    """
    # Norms across shells
    norm_5A = float(np.linalg.norm(z_5A))
    norm_10A = float(np.linalg.norm(z_10A))
    norm_15A = float(np.linalg.norm(z_15A))
    norm_20A = float(np.linalg.norm(z_20A))

    # Shell-to-shell spatial decay gradients
    grad_5_10 = norm_10A - norm_5A
    grad_10_15 = norm_15A - norm_10A
    grad_15_20 = norm_20A - norm_15A

    # First 4 principal projections of immediate 5A contact shell
    z5_p0 = float(z_5A[0]) if len(z_5A) > 0 else 0.0
    z5_p1 = float(z_5A[1]) if len(z_5A) > 1 else 0.0
    z5_p2 = float(z_5A[2]) if len(z_5A) > 2 else 0.0
    z5_p3 = float(z_5A[3]) if len(z_5A) > 3 else 0.0

    # First 4 principal projections of 10A shell
    z10_p0 = float(z_10A[0]) if len(z_10A) > 0 else 0.0
    z10_p1 = float(z_10A[1]) if len(z_10A) > 1 else 0.0
    z10_p2 = float(z_10A[2]) if len(z_10A) > 2 else 0.0
    z10_p3 = float(z_10A[3]) if len(z_10A) > 3 else 0.0

    return {
        'graph_norm_5A': norm_5A,
        'graph_norm_10A': norm_10A,
        'graph_norm_15A': norm_15A,
        'graph_norm_20A': norm_20A,
        'graph_grad_5_10': grad_5_10,
        'graph_grad_10_15': grad_10_15,
        'graph_grad_15_20': grad_15_20,
        'graph_z5_0': z5_p0,
        'graph_z5_1': z5_p1,
        'graph_z5_2': z5_p2,
        'graph_z5_3': z5_p3,
        'graph_z10_0': z10_p0,
        'graph_z10_1': z10_p1,
        'graph_z10_2': z10_p2,
        'graph_z10_3': z10_p3,
    }


def extract_graph_signatures_batch(
    z_5A: np.ndarray,
    z_10A: np.ndarray,
    z_15A: np.ndarray,
    z_20A: np.ndarray,
) -> pd.DataFrame:
    """Computes graph shell signature table for an array batch."""
    N = len(z_5A)
    records = []
    for i in range(N):
        records.append(extract_shell_signature(z_5A[i], z_10A[i], z_15A[i], z_20A[i]))
    return pd.DataFrame(records)
