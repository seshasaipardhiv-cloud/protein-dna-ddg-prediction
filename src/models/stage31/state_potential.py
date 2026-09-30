"""
Stage 31: Scalar State Potential Head
=====================================
Maps latent state embedding z (32) to scalar thermodynamic potential Φ:
    Φ(state) = Head(z_state)

Potential Modes:
1. FREE: Direct scalar potential
2. WT_ANCHORED: Φ_anchored(state) = Φ(state) - Φ(WT)  (so Φ(WT) = 0)
3. MEAN_CENTERED: Φ_centered(state) = Φ(state) - mean(Φ_complex)

Key Guarantee:
    ΔΦ = Φ(WT) - Φ(MUT) is strictly identical across all three modes
    due to gauge invariance.
"""

from typing import Dict, Optional, List, Tuple
import numpy as np


class StatePotentialHead:
    """
    Two-layer scalar potential head mapping latent embedding z (32) -> scalar Φ.
    """
    def __init__(self, latent_dim: int = 32, hidden_dim: int = 16, seed: int = 42):
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        rng = np.random.RandomState(seed)
        self.Wh = rng.randn(latent_dim, hidden_dim).astype(np.float64) * np.sqrt(2.0 / (latent_dim + hidden_dim))
        self.bh = np.zeros(hidden_dim, dtype=np.float64)
        self.W_phi = rng.randn(hidden_dim, 1).astype(np.float64) * np.sqrt(2.0 / (hidden_dim + 1))
        self.b_phi = np.zeros(1, dtype=np.float64)

    def compute_potential(self, z: np.ndarray) -> float:
        """Computes scalar potential Φ for a single latent state vector."""
        z_arr = np.asarray(z, dtype=np.float64).reshape(1, -1)
        h = np.maximum(0.0, z_arr @ self.Wh + self.bh)
        phi = float((h @ self.W_phi + self.b_phi)[0, 0])
        return phi

    def compute_potential_batch(self, Z: np.ndarray) -> np.ndarray:
        """Computes scalar potential array for a batch of latent states."""
        Z_arr = np.asarray(Z, dtype=np.float64)
        H = np.maximum(0.0, Z_arr @ self.Wh + self.bh)
        phi_batch = (H @ self.W_phi + self.b_phi).squeeze(-1)
        return phi_batch

    def fit_from_targets(
        self,
        Z_wt: np.ndarray,
        Z_mut: np.ndarray,
        y_targets: np.ndarray,
        learning_rate: float = 0.01,
        n_epochs: int = 50,
        l2_reg: float = 1e-4,
    ):
        """
        Fits potential head parameters so that Φ(WT) - Φ(MUT) ≈ y_targets.
        """
        N = len(y_targets)
        if N == 0:
            return

        y = np.asarray(y_targets, dtype=np.float64)
        # Precompute features: H_wt and H_mut
        for epoch in range(n_epochs):
            # Forward
            H_wt = np.maximum(0.0, Z_wt @ self.Wh + self.bh)
            H_mut = np.maximum(0.0, Z_mut @ self.Wh + self.bh)

            phi_wt = (H_wt @ self.W_phi + self.b_phi).squeeze(-1)
            phi_mut = (H_mut @ self.W_phi + self.b_phi).squeeze(-1)
            delta_phi = phi_wt - phi_mut  # (N,)

            diff = delta_phi - y  # (N,)
            loss = np.mean(diff ** 2)

            # Gradients for W_phi
            dH = H_wt - H_mut  # (N, hidden_dim)
            grad_W_phi = (dH.T @ diff[:, None]) / N + l2_reg * self.W_phi
            self.W_phi -= learning_rate * grad_W_phi

    def compute_anchored_potentials(
        self,
        phi_wt: float,
        phi_mut: float,
        mode: str = "free",
    ) -> Tuple[float, float]:
        """
        Applies anchoring or mean-centering transformation to state potentials.
        """
        if mode == "wt_anchored":
            # Φ(WT) is anchored to 0.0
            return 0.0, float(phi_mut - phi_wt)
        elif mode == "mean_centered":
            m = 0.5 * (phi_wt + phi_mut)
            return float(phi_wt - m), float(phi_mut - m)
        else:
            # Free potential
            return float(phi_wt), float(phi_mut)
