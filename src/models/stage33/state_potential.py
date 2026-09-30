"""
Stage 33: Scalar State Potential Head
=====================================
Maps latent state embedding z (32) to scalar thermodynamic potential Phi:
    Phi(state) = Head(z_state)

Potential Modes:
1. FREE: Direct scalar potential
2. WT_ANCHORED: Phi_anchored(state) = Phi(state) - Phi(WT) (so Phi(WT) = 0)
3. MEAN_CENTERED: Phi_centered(state) = Phi(state) - mean(Phi_complex)

Key Guarantee:
    DeltaPhi = Phi(WT) - Phi(MUT) is strictly identical across all modes
    due to gauge invariance.
"""

from typing import Dict, Optional, List, Tuple
import numpy as np


class StatePotentialHead:
    """
    Two-layer scalar potential head mapping latent embedding z (32) -> scalar Phi.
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
        z_arr = np.asarray(z, dtype=np.float64).reshape(1, -1)
        h = np.maximum(0.0, z_arr @ self.Wh + self.bh)
        phi = float((h @ self.W_phi + self.b_phi)[0, 0])
        return phi

    def compute_potential_batch(self, Z: np.ndarray) -> np.ndarray:
        Z_arr = np.asarray(Z, dtype=np.float64)
        H = np.maximum(0.0, Z_arr @ self.Wh + self.bh)
        phi_batch = (H @ self.W_phi + self.b_phi).squeeze(-1)
        return phi_batch

    def fit_from_targets(
        self,
        Z_wt: np.ndarray,
        Z_mut: np.ndarray,
        y_targets: np.ndarray,
        pairs: Optional[List[Tuple[int, int, float]]] = None,
        lambda_pair: float = 0.25,
        learning_rate: float = 0.01,
        n_epochs: int = 50,
        l2_reg: float = 1e-4,
    ):
        y = np.asarray(y_targets, dtype=np.float64)
        N = len(y)

        # Precompute pair indices if provided
        has_pairs = (pairs is not None) and (len(pairs) > 0) and (lambda_pair > 0)
        if has_pairs:
            pair_arr = np.asarray(pairs)
            idx_i = pair_arr[:, 0].astype(int)
            idx_j = pair_arr[:, 1].astype(int)
            rel_targets = pair_arr[:, 2].astype(np.float64)
            n_pairs = len(pair_arr)

        for _ in range(n_epochs):
            phi_wt = self.compute_potential_batch(Z_wt)
            phi_mut = self.compute_potential_batch(Z_mut)
            delta_phi = phi_wt - phi_mut
            err = delta_phi - y

            H_wt = np.maximum(0.0, Z_wt @ self.Wh + self.bh)
            H_mut = np.maximum(0.0, Z_mut @ self.Wh + self.bh)
            dH = (H_wt - H_mut)

            grad_W_phi = (dH.T @ err[:, None]) / N + l2_reg * self.W_phi

            if has_pairs:
                H_i = H_mut[idx_i]
                H_j = H_mut[idx_j]
                dH_pair = H_i - H_j
                phi_i = phi_mut[idx_i]
                phi_j = phi_mut[idx_j]
                pair_err = (phi_i - phi_j) - rel_targets
                grad_pair = (dH_pair.T @ pair_err[:, None]) / n_pairs
                grad_W_phi += lambda_pair * grad_pair

            self.W_phi -= learning_rate * grad_W_phi


class StatePotentialModel:
    """
    Combined state potential model handling anchoring modes.
    """
    def __init__(self, head: Optional[StatePotentialHead] = None, mode: str = "free"):
        self.head = head or StatePotentialHead()
        self.mode = mode.lower()

    def evaluate(self, z_wt: np.ndarray, z_mut: np.ndarray) -> Tuple[float, float, float]:
        phi_wt = self.head.compute_potential(z_wt)
        phi_mut = self.head.compute_potential(z_mut)

        if self.mode == "wt_anchored":
            delta = phi_wt - phi_mut
            return 0.0, -delta, delta
        elif self.mode == "mean_centered":
            mean_val = 0.5 * (phi_wt + phi_mut)
            return phi_wt - mean_val, phi_mut - mean_val, phi_wt - phi_mut
        else:
            return phi_wt, phi_mut, phi_wt - phi_mut
