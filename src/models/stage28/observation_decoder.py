"""
Stage 28 - Layer 4: Observation Decoder & Measurement Reconstruction
====================================================================
Transforms latent biological affinity predictions into observed literature measurements:
    y_hat_observed = (1 + gamma_source) * mu_hat + b_source + a_assay
Handles:
  - Known sources / assays via learned partial-pooling effects
  - Unseen sources / assays via population-level zero prior
  - Diagnostic holdout decoders (leave-source-out, population mode)
  - Decomposition into interpretable components (mu_hat, b_hat, a_hat, eps_hat)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union

class ObservationDecoder:
    """
    Decodes latent biological affinity mu_hat into expected raw observed literature measurement.
    """
    def __init__(
        self,
        b_source: Optional[Dict[str, float]] = None,
        gamma_source: Optional[Dict[str, float]] = None,
        a_assay: Optional[Dict[str, float]] = None,
        use_source_offset: bool = True,
        use_source_slope: bool = False,
        use_assay_effect: bool = True
    ):
        self.b_source = b_source if b_source is not None else {}
        self.gamma_source = gamma_source if gamma_source is not None else {}
        self.a_assay = a_assay if a_assay is not None else {}
        
        self.use_source_offset = use_source_offset
        self.use_source_slope = use_source_slope
        self.use_assay_effect = use_assay_effect

    def decode_single(
        self,
        mu_hat: float,
        source: str = 'UNKNOWN',
        assay: str = 'UNKNOWN',
        population_mode: bool = False
    ) -> float:
        """Decodes single mutation prediction into raw observed space."""
        if population_mode:
            return float(mu_hat)

        b = self.b_source.get(source, 0.0) if self.use_source_offset else 0.0
        g = self.gamma_source.get(source, 0.0) if self.use_source_slope else 0.0
        a = self.a_assay.get(assay, 0.0) if self.use_assay_effect else 0.0

        return float((1.0 + g) * mu_hat + b + a)

    def decode_batch(
        self,
        mu_hat: np.ndarray,
        sources: Union[List[str], np.ndarray],
        assays: Union[List[str], np.ndarray],
        population_mode: bool = False
    ) -> np.ndarray:
        """Decodes an array of latent predictions."""
        mu_hat = np.asarray(mu_hat, dtype=np.float64)
        N = len(mu_hat)
        
        if population_mode:
            return mu_hat.copy()

        b_vals = np.array([self.b_source.get(s, 0.0) for s in sources], dtype=np.float64) if self.use_source_offset else np.zeros(N)
        g_vals = np.array([self.gamma_source.get(s, 0.0) for s in sources], dtype=np.float64) if self.use_source_slope else np.zeros(N)
        a_vals = np.array([self.a_assay.get(a, 0.0) for a in assays], dtype=np.float64) if self.use_assay_effect else np.zeros(N)

        return (1.0 + g_vals) * mu_hat + b_vals + a_vals

    def get_components_dataframe(
        self,
        mutation_keys: List[str],
        pdb_ids: List[str],
        mu_hat: np.ndarray,
        sources: List[str],
        assays: List[str]
    ) -> pd.DataFrame:
        """Builds interpretability component table for each benchmark prediction."""
        N = len(mu_hat)
        b_vals = np.array([self.b_source.get(s, 0.0) for s in sources], dtype=np.float64) if self.use_source_offset else np.zeros(N)
        g_vals = np.array([self.gamma_source.get(s, 0.0) for s in sources], dtype=np.float64) if self.use_source_slope else np.zeros(N)
        a_vals = np.array([self.a_assay.get(a, 0.0) for a in assays], dtype=np.float64) if self.use_assay_effect else np.zeros(N)

        y_obs_hat = (1.0 + g_vals) * mu_hat + b_vals + a_vals

        return pd.DataFrame({
            "mutation_key": mutation_keys,
            "pdb_id": pdb_ids,
            "mu_biological_hat": mu_hat,
            "source_id": sources,
            "source_offset_b_hat": b_vals,
            "source_slope_gamma_hat": g_vals,
            "assay_id": assays,
            "assay_effect_a_hat": a_vals,
            "final_raw_prediction": y_obs_hat
        })
