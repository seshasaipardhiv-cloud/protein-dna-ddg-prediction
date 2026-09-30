"""
Stage 23: Global Pairwise Calibration Engine
============================================
Contains mathematical calibration models mapping pairwise signal p to champion residual correction:
  g(p) ~ r = y - y_champ

Mandatory Properties:
  - Zero-anchoring: g(0) = 0 across all models.
  - Low capacity to prevent cross-complex overfitting.
  - No per-mutation parameters.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge

class LinearGainCalibrator:
    """
    Fits optimal scalar alpha*:
      min_alpha sum_i (r_i - alpha * p_i)^2
      alpha* = sum(p * r) / sum(p^2)
    subject to bounds [0.0, 0.30].
    """
    def __init__(self, alpha_min: float = 0.0, alpha_max: float = 0.30):
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.alpha_ = None

    def fit(self, p: np.ndarray, r: np.ndarray):
        p = np.asarray(p, dtype=np.float64).ravel()
        r = np.asarray(r, dtype=np.float64).ravel()
        denom = np.sum(p ** 2)
        if denom < 1e-12:
            self.alpha_ = 0.0
        else:
            raw_alpha = float(np.sum(p * r) / denom)
            self.alpha_ = float(np.clip(raw_alpha, self.alpha_min, self.alpha_max))
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float32)
        if self.alpha_ is None:
            raise ValueError("Calibrator is not fitted.")
        return (self.alpha_ * p).astype(np.float32)


class MonotonicSplineCalibrator:
    """
    Fits a smooth, zero-anchored monotonic cubic spline:
      g(p) with g(0) = 0 and g'(p) >= 0.
    Uses quantile-anchored knot points with PCHIP interpolation.
    """
    def __init__(self, n_knots: int = 7):
        self.n_knots = n_knots
        self.knots_ = None
        self.vals_ = None
        self.spline_ = None

    def fit(self, p: np.ndarray, r: np.ndarray):
        p = np.asarray(p, dtype=np.float64).ravel()
        r = np.asarray(r, dtype=np.float64).ravel()

        # Quantile knot positions
        qs = np.linspace(0.02, 0.98, self.n_knots)
        knots = np.quantile(p, qs)
        # Filter knots near 0 to avoid duplicates, then explicitly insert exact 0.0
        knots = knots[np.abs(knots) > 0.06]
        knots = np.sort(np.unique(np.concatenate([knots, [0.0]])))

        vals = []
        for k in knots:
            if abs(k) < 1e-4:
                vals.append(0.0)
            else:
                window = 0.35
                mask = (p >= k - window) & (p <= k + window)
                if np.sum(mask) >= 5:
                    vals.append(float(np.mean(r[mask])))
                else:
                    vals.append(0.08 * k)
        vals = np.array(vals, dtype=np.float64)

        # Enforce zero anchor exactly: g(0) = 0
        zero_idx = np.where(knots == 0.0)[0][0]
        vals[zero_idx] = 0.0

        # Enforce monotonicity: non-decreasing
        # Positive side: vals[i] >= 0 and non-decreasing
        for i in range(zero_idx + 1, len(vals)):
            vals[i] = max(vals[i - 1], max(0.0, vals[i]))
        # Negative side: vals[i] <= 0 and non-decreasing toward 0
        for i in range(zero_idx - 1, -1, -1):
            vals[i] = min(vals[i + 1], min(0.0, vals[i]))

        self.knots_ = knots
        self.vals_ = vals
        self.spline_ = PchipInterpolator(knots, vals, extrapolate=False)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float32)
        if self.spline_ is None:
            raise ValueError("Calibrator is not fitted.")
        p_clipped = np.clip(p.astype(np.float64), self.knots_[0], self.knots_[-1])
        out = self.spline_(p_clipped)
        return out.astype(np.float32)


class IsotonicCalibrator:
    """
    Fits non-parametric zero-anchored isotonic regression:
      g(p) with g(0) = 0, g(p) non-decreasing, and out_of_bounds='clip'.
    """
    def __init__(self):
        self.iso_pos_ = None
        self.iso_neg_ = None

    def fit(self, p: np.ndarray, r: np.ndarray):
        p = np.asarray(p, dtype=np.float64).ravel()
        r = np.asarray(r, dtype=np.float64).ravel()

        p_pos = p[p > 0]
        r_pos = r[p > 0]
        p_neg = p[p < 0]
        r_neg = r[p < 0]

        # Anchor (0, 0)
        p_pos_anch = np.concatenate([[0.0], p_pos])
        r_pos_anch = np.concatenate([[0.0], r_pos])
        p_neg_anch = np.concatenate([p_neg, [0.0]])
        r_neg_anch = np.concatenate([r_neg, [0.0]])

        self.iso_pos_ = IsotonicRegression(y_min=0.0, increasing=True, out_of_bounds='clip').fit(p_pos_anch, r_pos_anch)
        self.iso_neg_ = IsotonicRegression(y_max=0.0, increasing=True, out_of_bounds='clip').fit(p_neg_anch, r_neg_anch)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float32)
        if self.iso_pos_ is None or self.iso_neg_ is None:
            raise ValueError("Calibrator is not fitted.")
        out = np.zeros_like(p, dtype=np.float32)
        pos_mask = (p > 0)
        neg_mask = (p < 0)
        if np.any(pos_mask):
            out[pos_mask] = self.iso_pos_.predict(p[pos_mask]).astype(np.float32)
        if np.any(neg_mask):
            out[neg_mask] = self.iso_neg_.predict(p[neg_mask]).astype(np.float32)
        return out


class PiecewiseLinearCalibrator:
    """
    Continuous piecewise linear model with saturation bounds:
      g(p) = clip(alpha * p, -c_neg, c_pos)
    Satisfies g(0) = 0 and sign(g(p)) = sign(p).
    """
    def __init__(self, init_alpha: float = 0.08, init_c: float = 0.5):
        self.init_alpha = init_alpha
        self.init_c = init_c
        self.alpha_ = None
        self.c_neg_ = None
        self.c_pos_ = None

    def fit(self, p: np.ndarray, r: np.ndarray):
        p = np.asarray(p, dtype=np.float64).ravel()
        r = np.asarray(r, dtype=np.float64).ravel()

        def loss(params):
            a, cn, cp = params
            pred = np.clip(a * p, -cn, cp)
            return float(np.sum((r - pred) ** 2))

        bnds = [(0.001, 0.35), (0.01, 3.0), (0.01, 3.0)]
        res = minimize(loss, [self.init_alpha, self.init_c, self.init_c], bounds=bnds)
        self.alpha_, self.c_neg_, self.c_pos_ = [float(x) for x in res.x]
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float32)
        if self.alpha_ is None:
            raise ValueError("Calibrator is not fitted.")
        out = np.clip(self.alpha_ * p, -self.c_neg_, self.c_pos_)
        return out.astype(np.float32)


class LowCapacityGAMCalibrator:
    """
    Low-degree smooth natural spline GAM with zero intercept:
      g(p) = sum_{j=1}^K w_j phi_j(p)
      subject to phi_j(0) = 0 and Ridge regularization.
    """
    def __init__(self, alpha_ridge: float = 1.0):
        self.alpha_ridge = alpha_ridge
        self.model_ = None
        self.knots_ = None

    def _transform(self, p: np.ndarray) -> np.ndarray:
        # Basis: [p, p*|p|, sign(p)*sqrt(|p|)] with zero-intercept property phi(0)=0
        p = np.asarray(p, dtype=np.float64).ravel()
        f1 = p
        f2 = p * np.abs(p)
        f3 = np.sign(p) * np.sqrt(np.abs(p))
        return np.column_stack([f1, f2, f3])

    def fit(self, p: np.ndarray, r: np.ndarray):
        p = np.asarray(p, dtype=np.float64).ravel()
        r = np.asarray(r, dtype=np.float64).ravel()
        Phi = self._transform(p)
        self.model_ = Ridge(alpha=self.alpha_ridge, fit_intercept=False)
        self.model_.fit(Phi, r)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float32)
        if self.model_ is None:
            raise ValueError("Calibrator is not fitted.")
        Phi = self._transform(p)
        out = self.model_.predict(Phi)
        return out.astype(np.float32)


class Bilinear2DCalibrator:
    """
    Smooth, low-capacity 2D correction surface:
      g(p, y_champ) = a1 * p + a2 * p * y_champ
    Strictly zero-anchored at p=0 (no pairwise signal => no correction).
    """
    def __init__(self, alpha_ridge: float = 1.0):
        self.alpha_ridge = alpha_ridge
        self.model_ = None

    def fit(self, p: np.ndarray, y_champ: np.ndarray, r: np.ndarray):
        p = np.asarray(p, dtype=np.float64).ravel()
        y_champ = np.asarray(y_champ, dtype=np.float64).ravel()
        r = np.asarray(r, dtype=np.float64).ravel()

        Phi = np.column_stack([p, p * y_champ])
        self.model_ = Ridge(alpha=self.alpha_ridge, fit_intercept=False)
        self.model_.fit(Phi, r)
        return self

    def predict(self, p: np.ndarray, y_champ: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float32).ravel()
        y_champ = np.asarray(y_champ, dtype=np.float32).ravel()
        if self.model_ is None:
            raise ValueError("Calibrator is not fitted.")
        Phi = np.column_stack([p, p * y_champ])
        out = self.model_.predict(Phi)
        return out.astype(np.float32)


class Stage23SafetyGate:
    """
    Dual-threshold safety gate for Stage 23 delivery.
    Working champion baseline: Stage 21 (R² = 0.257009, SSE = 1072.8873).
    Promoted if and only if candidate strictly beats working champion:
      SSE_cand < 1072.8873 and R²_cand > 0.257009
    Otherwise reverts cleanly to working champion.
    """
    def __init__(self, sse_champ: float = 1072.8873, r2_champ: float = 0.257009):
        self.sse_champ = float(sse_champ)
        self.r2_champ = float(r2_champ)

    def evaluate(self, y_true: np.ndarray, y_cand: np.ndarray, y_champ: np.ndarray):
        y_true = np.asarray(y_true, dtype=np.float64)
        y_cand = np.asarray(y_cand, dtype=np.float64)
        y_champ = np.asarray(y_champ, dtype=np.float64)

        sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
        sse_cand = float(np.sum((y_true - y_cand) ** 2))
        r2_cand = 1.0 - (sse_cand / sst) if sst > 1e-6 else -999.0

        is_promoted = (sse_cand < self.sse_champ) and (r2_cand > self.r2_champ)
        y_delivered = y_cand if is_promoted else y_champ
        sse_deliv = sse_cand if is_promoted else self.sse_champ
        r2_deliv = r2_cand if is_promoted else self.r2_champ

        return {
            "is_promoted": bool(is_promoted),
            "y_delivered": y_delivered.astype(np.float32),
            "sse_delivered": float(sse_deliv),
            "r2_delivered": float(r2_deliv),
            "raw_candidate_sse": float(sse_cand),
            "raw_candidate_r2": float(r2_cand),
            "delta_sse": float(sse_cand - self.sse_champ),
            "delta_r2": float(r2_cand - self.r2_champ)
        }
