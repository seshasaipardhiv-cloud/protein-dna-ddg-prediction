"""
Bound State Scalar Potential Head
==================================
Maps 112-dimensional molecular bound state representations to a scalar
thermodynamic potential Phi_bound(s) in R.

Enforces:
1. Exact parameter sharing between WT and MUT bound states
2. Flexible potential anchoring: free, WT-anchored (Phi_WT = 0), mean-centered
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional



class BoundPotentialHead:
    """
    MLP mapping latent state representation (32-dim) to scalar potential Phi_bound.
    Architecture: 32 -> 16 -> 1
    """
    def __init__(self, latent_dim: int = 32, hidden_dim: int = 16, seed: int = 42):
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        rng = np.random.RandomState(seed)

        # Layer 1: latent_dim -> hidden_dim
        self.W1 = rng.randn(latent_dim, hidden_dim).astype(np.float32) * np.sqrt(2.0 / latent_dim)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)

        # Layer 2: hidden_dim -> 1
        self.W2 = rng.randn(hidden_dim, 1).astype(np.float32) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(1, dtype=np.float32)

    def _gelu(self, x: np.ndarray) -> np.ndarray:
        return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))

    def forward(self, z: np.ndarray) -> np.ndarray:
        """
        Forward pass mapping latent state z to scalar Phi.
        z: shape (N, 32) or (32,)
        returns: shape (N,) or float
        """
        is_1d = (z.ndim == 1)
        Z = np.atleast_2d(z)
        h = self._gelu(Z @ self.W1 + self.b1)
        phi = (h @ self.W2 + self.b2).ravel()
        return float(phi[0]) if is_1d else phi


class BoundStatePotential:
    """
    Unified bound state potential model combining state projection and potential head.
    """
    def __init__(
        self,
        in_dim: int = 112,
        latent_dim: int = 32,
        hidden_dim: int = 16,
        seed: int = 42,
        anchor_mode: str = "free",
    ):
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.anchor_mode = anchor_mode.lower()
        rng = np.random.RandomState(seed)

        # State encoder projection: 112 -> 64 -> 32
        self.W_enc1 = rng.randn(in_dim, 64).astype(np.float32) * np.sqrt(2.0 / in_dim)
        self.b_enc1 = np.zeros(64, dtype=np.float32)

        self.W_enc2 = rng.randn(64, latent_dim).astype(np.float32) * np.sqrt(2.0 / 64)
        self.b_enc2 = np.zeros(latent_dim, dtype=np.float32)

        # Potential head
        self.head = BoundPotentialHead(latent_dim=latent_dim, hidden_dim=hidden_dim, seed=seed + 1)

    def _gelu(self, x: np.ndarray) -> np.ndarray:
        return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))

    def encode_state(self, state_vector: np.ndarray) -> np.ndarray:
        is_1d = (state_vector.ndim == 1)
        X = np.atleast_2d(state_vector)
        h = self._gelu(X @ self.W_enc1 + self.b_enc1)
        z = h @ self.W_enc2 + self.b_enc2
        # L2 normalize latent state representation
        norms = np.linalg.norm(z, axis=-1, keepdims=True)
        z = z / np.maximum(norms, 1e-12)
        return z[0] if is_1d else z

    def compute_potential(self, state_vector: np.ndarray) -> np.ndarray:
        z = self.encode_state(state_vector)
        return self.head.forward(z)

    def compute_complex_potentials(
        self,
        wt_vectors: np.ndarray,
        mut_vectors: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes (phi_wt, phi_mut, delta_phi) for batch of states.
        Enforces specified anchoring mode.
        """
        phi_wt = self.compute_potential(wt_vectors)
        phi_mut = self.compute_potential(mut_vectors)

        if self.anchor_mode == "wt_anchored":
            # Shift such that phi_wt = 0, phi_mut = -(phi_wt - phi_mut)
            delta_phi = phi_wt - phi_mut
            phi_mut = -delta_phi
            phi_wt = np.zeros_like(phi_wt)
        elif self.anchor_mode == "mean_centered":
            mean_val = 0.5 * (phi_wt + phi_mut)
            phi_wt = phi_wt - mean_val
            phi_mut = phi_mut - mean_val
            delta_phi = phi_wt - phi_mut
        else:
            # Free mode: delta_phi = phi_wt - phi_mut
            delta_phi = phi_wt - phi_mut

        return phi_wt, phi_mut, delta_phi
