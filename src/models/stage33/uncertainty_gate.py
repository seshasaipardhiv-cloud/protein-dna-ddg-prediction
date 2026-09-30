"""
Stage 33: Aleatoric Uncertainty Confidence Gate
===============================================
Computes:
    G_uncertainty(sigma^2) = 1 / (1 + beta * sigma^2) in [0, 1]

Physics & Safety Rationale:
---------------------------
High observation noise or structural ambiguity should not corrupt the
global prediction. The uncertainty gate smoothly down-weights mutations
with high aleatoric predictive variance, guaranteeing that ambiguous
or noisy measurements do not blow up squared error.
"""

import numpy as np
from typing import Union


class UncertaintyConfidenceGate:
    """
    Rational decay confidence gate G_uncertainty(sigma^2) in [0, 1].
    """
    def __init__(self, beta: float = 1.0):
        self.beta = max(0.0, beta)

    def forward(self, sigma_sq: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Computes gate value in [0, 1].
        sigma_sq: predictive variance sigma^2 >= 0.
        """
        is_scalar = np.isscalar(sigma_sq)
        s_arr = np.maximum(0.0, np.asarray(sigma_sq, dtype=np.float64))

        gate = 1.0 / (1.0 + self.beta * s_arr)
        return float(gate) if is_scalar else gate


def compute_uncertainty_gate(
    sigma_sq: float,
    beta: float = 1.0,
) -> float:
    gate = UncertaintyConfidenceGate(beta=beta)
    return float(gate.forward(sigma_sq))


def compute_uncertainty_gate_batch(
    sigma_sq_batch: np.ndarray,
    beta: float = 1.0,
) -> np.ndarray:
    gate = UncertaintyConfidenceGate(beta=beta)
    return gate.forward(sigma_sq_batch)
