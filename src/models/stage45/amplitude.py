"""
Stage 45 - Amplitude Calibration Module
Implements bounded, saturating amplitude function amplitude(|c_PDA|) for Model E:
  amplitude(u) = u / (1 + gamma * u)
Learned strictly on training OOF folds to avoid extreme corrections.
"""

import numpy as np
from scipy.optimize import minimize

class BoundedAmplitudeModel:
    """
    Saturating amplitude transfer function:
      amp(u) = u / (1 + gamma * u)
    where gamma >= 0 is a saturation damping parameter learned on training OOF folds.
    """
    def __init__(self, gamma: float = 0.1, max_amplitude: float = 2.0):
        self.gamma = float(gamma)
        self.max_amplitude = float(max_amplitude)
        self.is_fitted_ = False

    def transform(self, u: np.ndarray) -> np.ndarray:
        """Apply saturating amplitude function."""
        u_arr = np.asarray(u, dtype=np.float64)
        amp = u_arr / (1.0 + self.gamma * np.abs(u_arr))
        return np.clip(amp, 0.0, self.max_amplitude)

    def fit(self, abs_c_pda: np.ndarray, abs_e41: np.ndarray):
        """
        Fit gamma strictly on training OOF data by minimizing MSE between
        scaled amplitude and observed error magnitude.
        """
        u = np.asarray(abs_c_pda, dtype=np.float64)
        target = np.asarray(abs_e41, dtype=np.float64)
        
        # Loss function with regularization
        def loss(params):
            g, scale = params
            pred = scale * (u / (1.0 + g * u))
            mse = np.mean((target - pred) ** 2)
            reg = 0.01 * (g ** 2)
            return mse + reg

        res = minimize(
            loss,
            x0=[0.1, 1.0],
            bounds=[(0.0, 5.0), (0.01, 2.0)],
            method="L-BFGS-B"
        )
        self.gamma = float(res.x[0])
        self.is_fitted_ = True
        return self
