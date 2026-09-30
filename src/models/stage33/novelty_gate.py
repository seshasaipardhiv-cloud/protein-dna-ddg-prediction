"""
Stage 33: Smooth Novelty Attenuation Gate
==========================================
Computes:
    G_novelty(d_nov) = sigmoid((tau_nov - d_nov) / T) in [0, 1]

Physics & Safety Rationale:
---------------------------
Stage 32 demonstrated that transferring un-gated potential corrections to
extreme novel structural folds (98.8% of test complexes) causes variance inflation.
The smooth novelty gate gracefully closes (G_novelty -> 0) as distance d_nov
exceeds tau_nov, guaranteeing that the model smoothly reverts to the Stage 26 champion.
"""

import numpy as np
from typing import Union, Optional


class NoveltyAttenuationGate:
    """
    Smooth sigmoid-based novelty attenuation gate G_novelty(d_nov) in [0, 1].
    """
    def __init__(self, tau_nov: float = 2.0, temperature: float = 0.5):
        self.tau_nov = tau_nov
        self.temperature = max(1e-4, temperature)

    def forward(self, d_nov: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Computes gate value in [0, 1].
        d_nov: distance to nearest training scaffold/state.
        """
        is_scalar = np.isscalar(d_nov)
        d_arr = np.asarray(d_nov, dtype=np.float64)

        # z = (tau_nov - d_nov) / T
        z = (self.tau_nov - d_arr) / self.temperature
        # Numerically stable sigmoid
        gate = np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))

        return float(gate) if is_scalar else gate


def compute_novelty_gate(
    d_nov: float,
    tau_nov: float = 2.0,
    temperature: float = 0.5,
) -> float:
    gate = NoveltyAttenuationGate(tau_nov=tau_nov, temperature=temperature)
    return float(gate.forward(d_nov))


def compute_novelty_gate_batch(
    d_nov_batch: np.ndarray,
    tau_nov: float = 2.0,
    temperature: float = 0.5,
) -> np.ndarray:
    gate = NoveltyAttenuationGate(tau_nov=tau_nov, temperature=temperature)
    return gate.forward(d_nov_batch)
