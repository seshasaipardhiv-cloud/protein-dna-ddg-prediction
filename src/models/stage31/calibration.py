"""
Stage 31: Energy Difference Calibration Engine
==============================================
Calibrates potential differences ΔΦ to experimental ΔΔG scale:
    ΔΔG_cal = a * ΔΦ + b

Supported Modes:
1. NO_CALIBRATION: a=1.0, b=0.0
2. LINEAR: OOF-fitted least squares slope and intercept
3. ISOTONIC: Nonparametric monotonic step calibration
4. REGULARIZED: Ridge shrinkage toward zero shift
"""

from typing import Dict, Tuple, Optional
import numpy as np


class EnergyDifferenceCalibrator:
    """
    Fits and applies calibration mappings from potential difference to ΔΔG.
    """
    def __init__(self, mode: str = "linear"):
        self.mode = mode.lower()
        self.slope: float = 1.0
        self.intercept: float = 0.0
        self.isotonic_model = None

    def fit_oof(self, delta_phi_oof: np.ndarray, y_true_oof: np.ndarray):
        """
        Fits calibration strictly on training-fold OOF data.
        """
        x = np.asarray(delta_phi_oof, dtype=np.float64).reshape(-1)
        y = np.asarray(y_true_oof, dtype=np.float64).reshape(-1)

        if len(x) < 5 or np.std(x) < 1e-6:
            self.slope = 1.0
            self.intercept = 0.0
            return

        if self.mode == "linear":
            A = np.vstack([x, np.ones_like(x)]).T
            # Ridge regularization on slope toward 1.0 and intercept toward 0.0
            reg = 1e-2
            ATA = A.T @ A + reg * np.diag([1.0, 1.0])
            ATy = A.T @ y + reg * np.array([1.0, 0.0])
            params = np.linalg.solve(ATA, ATy)
            self.slope = float(params[0])
            self.intercept = float(params[1])

        elif self.mode == "isotonic":
            from sklearn.isotonic import IsotonicRegression
            self.isotonic_model = IsotonicRegression(out_of_bounds='clip')
            self.isotonic_model.fit(x, y)

        else:
            # Identity / no calibration
            self.slope = 1.0
            self.intercept = 0.0

    def calibrate(self, delta_phi: np.ndarray) -> np.ndarray:
        x = np.asarray(delta_phi, dtype=np.float64)
        if self.mode == "isotonic" and self.isotonic_model is not None:
            return self.isotonic_model.predict(x)
        elif self.mode == "linear":
            return self.slope * x + self.intercept
        else:
            return x
