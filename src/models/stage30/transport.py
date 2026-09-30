"""
Stage 30: Counterfactual Patch Transport & Quality Scoring
==========================================================
Transports an analogue mutation transformation into the target patch frame:
    Source Canonical Frame -> Alignment -> Target Canonical Frame

Calculates Transport Quality Q_transport based on:
    1. Geometry transport error (RMSD of aligned local coordinates)
    2. Contact transport error (mismatch in contact topology delta)
    3. Chemistry transport compatibility

High transport quality Q -> high transfer weight.
Poor alignment -> analogue is downweighted toward zero.
"""

from typing import Dict, Optional, Tuple
import numpy as np

from .transformation import MutationTransformation


def compute_transport_quality(
    target_trans: MutationTransformation,
    source_trans: MutationTransformation,
    tau_transport: float = 2.0,
) -> float:
    """
    Computes counterfactual transport quality in [0, 1].
    """
    # 1. Geometry error: difference in geometric shifts
    err_geom = np.linalg.norm(target_trans.t_geom - source_trans.t_geom)

    # 2. Contact error: mismatch in signed contact change
    err_contact = np.linalg.norm(target_trans.t_contact - source_trans.t_contact)

    # 3. Chemical alignment: dot product of chemical delta
    t_dot = np.dot(target_trans.t_chem, source_trans.t_chem)
    norm_prod = (np.linalg.norm(target_trans.t_chem) * np.linalg.norm(source_trans.t_chem)) + 1e-9
    chem_alignment = max(0.0, float(t_dot / norm_prod))

    # Total transport error
    transport_err = 0.5 * err_geom + 0.5 * err_contact + (1.0 - chem_alignment) * 2.0

    q_score = float(np.exp(-transport_err / max(tau_transport, 1e-4)))
    return float(np.clip(q_score, 0.0, 1.0))
