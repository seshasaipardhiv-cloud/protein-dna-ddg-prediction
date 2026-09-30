"""
Stage 29: Analogue Uncertainty & Evidence Weighting
===================================================
Quantifies prediction confidence based on:
    1. Retrieval disagreement: variance among top-K retrieved analogue mutation effects
    2. Measurement quality: experimental variance and replicate counts in retrieved analogues
    3. Structural distance: motif distance between query and retrieved analogues
"""

from typing import Dict, List, Optional
import numpy as np

from .motif_atlas import AtlasEntry
from .retrieval import RetrievalResult


def compute_retrieval_uncertainty(
    retrieval: RetrievalResult,
    min_variance: float = 0.05,
) -> Dict[str, float]:
    """
    Computes uncertainty metrics for an analogue retrieval result.
    """
    if len(retrieval.top_entries) == 0:
        return {
            'retrieval_var': 2.0,
            'retrieval_std': np.sqrt(2.0),
            'exp_pooled_var': 1.0,
            'total_uncertainty': np.sqrt(3.0),
            'confidence_score': 0.0,
        }

    # 1. Retrieval disagreement variance
    ret_var = max(float(retrieval.retrieval_variance), min_variance)

    # 2. Experimental pooled variance from atlas entries
    exp_vars = []
    for e in retrieval.top_entries:
        s = e.ddg_std if e.ddg_std > 0 else 0.2
        exp_vars.append(s ** 2)
    exp_pooled_var = float(np.mean(exp_vars)) if len(exp_vars) > 0 else 0.1

    # 3. Distance penalty: as nearest distance grows, uncertainty scales up
    d_penalty = max(0.0, (retrieval.nearest_distance - 1.0) * 0.1)

    total_var = ret_var + exp_pooled_var + d_penalty
    total_std = np.sqrt(total_var)

    # Confidence score in [0, 1]
    confidence = float(np.exp(-total_std))

    return {
        'retrieval_var': ret_var,
        'retrieval_std': float(np.sqrt(ret_var)),
        'exp_pooled_var': exp_pooled_var,
        'total_uncertainty': float(total_std),
        'confidence_score': confidence,
    }
